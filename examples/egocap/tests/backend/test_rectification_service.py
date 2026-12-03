# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The rectification tool without HTTP: what is saved for each camera role against what the run applies, the
plan file, a preview planned as the launcher plans, and what a recorded take says was done to its video.

The calibrations are synthetic lenses of both models, the pictures are rendered here, and the launcher's part
is played by planning with the library and writing the record it would write.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import zarr

from egocap.calibration import rectification_files
from egocap.calibration.files import CalibrationFileError, intrinsics_from_record
from egocap.calibration.rectification_files import RECORD_UNREADABLE, TakeCamera, plan_path, write_plan
from egocap.calibration.rectify import (
    ALIASING_RATIO,
    OutputGeometry,
    RectificationError,
    RectificationPlan,
    checked_geometry,
    plan_rectification,
    rectification_problems,
    share_text,
)
from egocap_web import rectification_service
from egocap_web.calibration_common import ROLE_PHRASES, CalibrationRefusal
from egocap_web.rectification_service import (
    ENABLED_NOT_STATED,
    NO_PICTURE,
    PLAN_FILE_NOTE,
    PLAN_NOT_WRITTEN,
    RECTIFICATION_OFF_NOTE,
    ROLE_DISAGREES_NOTE,
    STREAMS_UNKNOWN_NOTE,
    STREAMS_UNREAD_NOTE,
    RectificationService,
    bridged_stream,
    camera_as_recorded,
    camera_streams,
    declared_divisor,
    newest_uncorrected_takes,
    planned,
    planning_source,
    read_plans,
    record_size_problem,
    recorded_rectification,
    release_planner,
    restarts_waiting,
    role_camera,
    standing,
    station_notes,
    streams_reported,
)
from egocap_web.streams_state import CameraStream, StreamsState, UnreadStreams
from tests.recording.unit.calibration_rectify_helpers import (
    FISHEYE_SIZE,
    fisheye_record,
    good_record,
    smooth_image,
)

HEAD, WRIST = "head_camera", "left_wrist_camera"
HEAD_FILE, WRIST_FILE = "head_camera_intrinsics.json", "left_wrist_camera_intrinsics.json"
ROLES = [("ego", HEAD), ("wrist_left", WRIST), ("wrist_right", None)]
LOGGER = "isaaccapture.egocap.rectification_service"
#: The picture the bridge receives from the head camera, which it publishes divided by two.
SOURCE = (2 * FISHEYE_SIZE[0], 2 * FISHEYE_SIZE[1])
STAMP = {"divisor": 2, "source_size_wh": list(SOURCE)}
#: A correction of the head camera as the page sends it, and one of a camera calibrated at its own size.
HEAD_CHOICE = {
    "output_size_wh": [960, 720],
    "balance": 0.0,
    "fov_scale": 1.0,
    "allow_border": False,
    "K": None,
    "oversample": 1,
}
SMALL_CHOICE = {**HEAD_CHOICE, "output_size_wh": [640, 480]}
#: A matrix the operator states outright for a 640x480 corrected picture.
STATED_K = [[400.0, 0.0, 319.5], [0.0, 400.0, 239.5], [0.0, 0.0, 1.0]]
#: What the backend says of a calibration whose picture size is beyond the planner's gates.
TOO_LARGE = "it holds a number too large to be a calibration value"


def image_of(text: str) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(base64.b64decode(text), dtype=np.uint8), cv2.IMREAD_COLOR)


def jpeg_of(image: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", image)[1].tobytes()


def install(directory: Path, name: str, record) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(record if isinstance(record, str) else json.dumps(record))


def head_record(**changes) -> dict:
    """The head camera's lens: a fisheye solved on the published picture, stamped with its stream."""
    return fisheye_record(**{"stream": STAMP, "camera": HEAD, **changes})


def launcher_plan(record: dict, source, choice: dict, name: str = HEAD_FILE) -> RectificationPlan:
    """The plan the launcher builds for ``choice`` from a calibration file's content: for the picture the bridge
    receives, with the divisor the file declares. ``RectificationError`` when the planner refuses it."""
    intrinsics = intrinsics_from_record(record, name)
    return plan_rectification(
        intrinsics, source, OutputGeometry.from_record(choice), calibration_divisor=declared_divisor(intrinsics)
    )


def launcher_applied(record: dict, source, choice: dict, name: str = HEAD_FILE) -> dict:
    """What the launcher writes of a stream it corrected with ``choice``: the plan's record and its table. The
    lens file's hash is the one of the file ``install`` writes for ``record``."""
    plan = launcher_plan(record, source, choice, name)
    width, height = plan.table_size_wh
    table = {"file": "head.icrmap", "fnv1a64": "f" * 8, "bytes": 48 + 8 * width * height}
    lens = hashlib.sha256(json.dumps(record).encode()).hexdigest()
    return {**plan.metadata(calibration_file=name, calibration_sha256=lens), "table": table}


def planners_refusal(record: dict, source, choice: dict, name: str = HEAD_FILE) -> str:
    """The sentence the planner refuses ``choice`` with for a calibration, planned as the launcher plans. Its
    words are the library's, which its own tests pin: here they only have to reach the page whole."""
    with pytest.raises(RectificationError) as refusal:
        launcher_plan(record, source, choice, name)
    return str(refusal.value)


def geometry_refusal(choice) -> str:
    """The sentence the planner refuses a geometry with before it looks at any calibration."""
    with pytest.raises(RectificationError) as refusal:
        checked_geometry(OutputGeometry.from_record(choice))
    return str(refusal.value)


def share_left_empty(record: dict, source, choice: dict, name: str = HEAD_FILE) -> str:
    """The share of the corrected picture ``choice`` leaves without a source pixel, as the planner words one."""
    return share_text(launcher_plan(record, source, {**choice, "allow_border": True}, name).outside_share)


def launcher_figures(record: dict, source, output_size) -> dict:
    """The figures of the plan the launcher would build for a geometry of ``output_size`` at balance 0."""
    intrinsics = intrinsics_from_record(record, HEAD_FILE)
    geometry = OutputGeometry(tuple(output_size))
    return plan_rectification(
        intrinsics, source, geometry, calibration_divisor=declared_divisor(intrinsics)
    ).figures()


def head_stream(rectification: dict | None = None) -> CameraStream:
    if rectification is None:
        return CameraStream(HEAD, "head", "ego", SOURCE, 2, FISHEYE_SIZE, None)
    # A corrected stream is published at the corrected size: the table's picture divided by the oversample.
    divisor = rectification.get("oversample", 1)
    return CameraStream(HEAD, "head", "ego", SOURCE, divisor, tuple(rectification["image_size_wh"]), rectification)


def streams(*cameras: CameraStream) -> StreamsState:
    return StreamsState(cameras={stream.camera: stream for stream in cameras})


def write_take(path: Path, camera: str, picture: np.ndarray, frames: int = 3) -> Path:
    """A finalized take holding ``frames`` copies of one picture as the camera's video."""
    path.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    root.create_group(camera).create_array("capture_time", data=100.0 + np.arange(frames) / 30.0)
    size = (picture.shape[1], picture.shape[0])
    writer = cv2.VideoWriter(str(path / f"{camera}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, size)
    for _ in range(frames):
        writer.write(picture)
    writer.release()
    return path


def aged(episode: Path, camera: str, seconds: float) -> Path:
    """Set when a take's video was last changed, which is what orders takes by age."""
    os.utime(episode / f"{camera}.mp4", (seconds, seconds))
    return episode


def refusal_of(action) -> tuple[int, str]:
    with pytest.raises(CalibrationRefusal) as refused:
        action()
    return refused.value.status, refused.value.detail


async def refused(work, status: int, detail: str | None = None) -> CalibrationRefusal:
    with pytest.raises(CalibrationRefusal) as caught:
        await work
    assert caught.value.status == status, caught.value.detail
    if detail is not None:
        assert caught.value.detail == detail
    return caught.value


class Host:
    """The calibration service as the rectification tool asks it."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.roles: dict[str, str | None] = dict(ROLES)
        self.live: dict[str, bytes] = {}
        self.refreshed = 0

    def calibration_dir(self) -> Path:
        return self.directory

    def camera_for(self, role: str) -> str | None:
        return self.roles.get(role)

    async def refresh_roles(self) -> None:
        self.refreshed += 1

    def live_picture(self, camera: str | None):
        return SimpleNamespace(jpeg=self.live[camera]) if camera in self.live else None


@pytest.fixture
def station(tmp_path) -> Path:
    return tmp_path / "calibration"


@pytest.fixture
def output(tmp_path) -> Path:
    made = tmp_path / "recordings"
    made.mkdir()
    return made


def tool(station: Path, output: Path, state: StreamsState | None = None) -> tuple[RectificationService, Host]:
    host = Host(station)
    return RectificationService(host=host, streams=state or StreamsState(), output_root=output), host


@pytest.fixture(autouse=True)
def _nothing_said_yet():
    # What was last said of a plan file, and the planner's last word on a saved choice, are remembered per path,
    # and tmp paths do not repeat; cleared all the same.
    rectification_service._SAID.clear()
    rectification_service._VERDICTS.clear()


def any_size(*cameras: str) -> dict:
    """A search for the newest take of each camera, whatever the size of its picture."""
    return dict.fromkeys(cameras)


# --- what a recorded take says was done to its video ----------------------------------------------------------


def test_a_take_says_its_video_was_corrected_in_its_sessions_record_or_in_its_own(tmp_path):
    episode = tmp_path / "session_a" / "episode_0"
    episode.mkdir(parents=True)
    # No record at all: recorded as received.
    assert recorded_rectification(episode, HEAD) is None
    entry = {"rectified": True, "K": STATED_K, "image_size_wh": [640, 480], "dist_coeffs": [0.0] * 5}
    (episode.parent / "rectification.json").write_text(json.dumps({"version": 1, "cameras": {HEAD: entry}}))
    assert recorded_rectification(episode, HEAD) == entry
    # A camera the session's record does not list was recorded as received.
    assert recorded_rectification(episode, WRIST) is None
    # An offline corrected copy keeps its record inside the episode, and lists the cameras it left alone too.
    copy = tmp_path / "session_a_rectified" / "episode_0"
    copy.mkdir(parents=True)
    left = {"rectified": False, "reason": "no camera role was given for this video"}
    (copy / "rectification.json").write_text(json.dumps({"version": 1, "cameras": {HEAD: entry, WRIST: left}}))
    assert recorded_rectification(copy, HEAD) == entry and recorded_rectification(copy, WRIST) is None


def test_a_camera_listed_without_a_description_is_corrected_all_the_same(tmp_path):
    episode = tmp_path / "session_a" / "episode_0"
    episode.mkdir(parents=True)
    (episode.parent / "rectification.json").write_text(json.dumps({"cameras": {HEAD: True, WRIST: None}}))
    assert recorded_rectification(episode, HEAD) == {} and recorded_rectification(episode, WRIST) == {}


@pytest.mark.parametrize("content", ["{not json", "[]", '{"version": 1}', '{"cameras": ["head_camera"]}'])
def test_a_record_that_cannot_be_read_is_never_taken_for_video_recorded_as_received(tmp_path, content):
    episode = tmp_path / "session_a" / "episode_0"
    episode.mkdir(parents=True)
    (episode.parent / "rectification.json").write_text(content)
    assert refusal_of(lambda: recorded_rectification(episode, HEAD)) == (409, RECORD_UNREADABLE)
    assert str(tmp_path) not in RECORD_UNREADABLE


def test_the_camera_as_a_take_saw_it_is_the_corrected_one_when_the_take_was_recorded_corrected(tmp_path, station):
    install(station, HEAD_FILE, head_record())
    install(station, WRIST_FILE, good_record())
    episode = tmp_path / "session_a" / "episode_0"
    episode.mkdir(parents=True)
    # Recorded as received: the lens installed for the role, whichever role is asked for.
    seen = camera_as_recorded(episode, HEAD, station)
    assert (seen.rectified, seen.intrinsics.model, seen.intrinsics.image_size_wh) == (
        False,
        "fisheye",
        FISHEYE_SIZE,
    )
    assert camera_as_recorded(episode, WRIST, station, "wrist_left").intrinsics.model == "pinhole"
    # Recorded corrected: the ideal pinhole camera the take's own record describes, not the lens.
    applied = launcher_applied(head_record(), SOURCE, HEAD_CHOICE)
    (episode.parent / "rectification.json").write_text(json.dumps({"version": 1, "cameras": {HEAD: applied}}))
    seen = camera_as_recorded(episode, HEAD, station)
    assert seen.rectified and seen.intrinsics.model == "pinhole" and not seen.intrinsics.dist.any()
    assert seen.intrinsics.image_size_wh == (960, 720) and seen.intrinsics.K.tolist() == applied["K"]
    # The lens file takes no part then, and need not be there.
    (station / HEAD_FILE).unlink()
    assert camera_as_recorded(episode, HEAD, station).rectified
    # For a take recorded as received it is the caller's to say which file is missing.
    with pytest.raises(CalibrationFileError, match="left_wrist_camera_intrinsics.json could not be read"):
        (station / WRIST_FILE).unlink()
        camera_as_recorded(episode, WRIST, station, "wrist_left")


def test_a_take_recorded_corrected_whose_record_describes_no_camera_is_refused(tmp_path, station):
    episode = tmp_path / "session_a" / "episode_0"
    episode.mkdir(parents=True)
    (episode.parent / "rectification.json").write_text(json.dumps({"cameras": {HEAD: {"rectified": True}}}))
    status, detail = refusal_of(lambda: camera_as_recorded(episode, HEAD, station))
    assert status == 409
    assert detail == (
        "this take's video was recorded corrected, and rectification.json: K must be a finite 3x3 matrix"
    )


def test_a_record_of_another_picture_size_than_the_takes_video_is_said_of_the_record():
    applied = launcher_applied(head_record(), SOURCE, HEAD_CHOICE)
    corrected = TakeCamera(intrinsics_from_record(applied, "rectification.json"), True)
    assert record_size_problem(corrected, (960, 720)) is None
    # Nothing installed is at fault, and calibrating again would not cure it: the sentence is about the record.
    assert record_size_problem(corrected, (640, 480)) == (
        "this take's rectification.json says its corrected picture is 960x720, and its video is 640x480: the "
        "record is not of this video"
    )
    # A take recorded as received is held to its lens file by each tool, in that tool's words.
    lens = TakeCamera(intrinsics_from_record(head_record(), HEAD_FILE), False)
    assert record_size_problem(lens, (320, 240)) is None


# --- the saved choices ----------------------------------------------------------------------------------------


def test_the_choices_the_page_is_shown_are_the_ones_the_librarys_plan_file_holds(station):
    assert read_plans(station) == {}
    plans = {"ego": {"enabled": True, **HEAD_CHOICE}, "wrist_left": {"enabled": False, **SMALL_CHOICE}}
    write_plan(station, plans)
    assert plan_path(station) == station / "rectification" / "plan.json"
    assert read_plans(station) == plans


def test_a_choice_read_from_the_file_comes_back_checked_and_in_plain_types(station):
    by_hand = {"ego": {"enabled": True, "output_size_wh": [960, 720], "K": STATED_K}}
    install(station / "rectification", "plan.json", {"version": 1, "cameras": by_hand})
    # What the file leaves out is what the planner takes when it is not said.
    assert read_plans(station) == {
        "ego": {
            "enabled": True,
            "output_size_wh": [960, 720],
            "balance": 0.0,
            "fov_scale": 1.0,
            "allow_border": False,
            "K": STATED_K,
            "oversample": 1,
        }
    }


@pytest.mark.parametrize(
    ("content", "said"),
    [
        ("{not json", "plan.json is not valid JSON"),
        ('{"version": 2, "cameras": {}}', "plan.json is not a version 1 plan with a cameras object"),
        ('{"version": 1, "cameras": []}', "plan.json is not a version 1 plan with a cameras object"),
        # One entry that does not say whether it is switched on makes the whole file one the launcher will not
        # start on, so none of it is shown as saved either.
        (
            json.dumps({"version": 1, "cameras": {"ego": {"enabled": True, **HEAD_CHOICE}, "wrist_left": 7}}),
            "plan.json does not say whether its entry for wrist_left is enabled",
        ),
        (
            json.dumps({"version": 1, "cameras": {"chest": {"enabled": "yes", **SMALL_CHOICE}}}),
            "plan.json does not say whether its entry for chest is enabled",
        ),
    ],
)
def test_a_plan_file_the_launcher_would_not_start_on_holds_nothing_and_says_so_once(
    station, caplog, content, said
):
    install(station / "rectification", "plan.json", content)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert read_plans(station) == {} and read_plans(station) == {}
    # The listing reads the file at every poll, so a file that stays damaged is said once, in the words the
    # launcher's refusal carries.
    assert caplog.text.count(f"The saved rectification choices are not used: {said}") == 1
    assert str(station) not in caplog.text
    # Saving writes it again whole, which is how it is repaired from the page.
    write_plan(station, {"ego": {"enabled": True, **HEAD_CHOICE}})
    assert list(read_plans(station)) == ["ego"]


def test_an_entry_whose_geometry_is_not_well_formed_is_left_out_and_the_rest_stand(station, caplog):
    cameras = {
        "ego": {"enabled": True, **HEAD_CHOICE},
        "wrist_left": {"enabled": True, **SMALL_CHOICE, "output_size_wh": [641, 480]},
        "wrist_right": {"enabled": True, **SMALL_CHOICE, "balance": 10**400},
        # A role this station does not have is nothing to it.
        "chest": {"enabled": True, **SMALL_CHOICE, "output_size_wh": "large"},
    }
    # A role written as null is one without an entry: nothing is wrong with it, and nothing is said.
    install(station / "rectification", "plan.json", {"version": 1, "cameras": {"ego": None, "wrist_left": None}})
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert read_plans(station) == {} and caplog.text == ""
    install(station / "rectification", "plan.json", {"version": 1, "cameras": cameras})
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert read_plans(station) == {"ego": {"enabled": True, **HEAD_CHOICE}}
        read_plans(station)
    assert caplog.text.count("Saved rectification choices left out") == 1
    assert f"wrist_left: {geometry_refusal(cameras['wrist_left'])}" in caplog.text
    # A whole number no float can hold is no balance to the planner, which says so in its own words.
    assert f"wrist_right: {geometry_refusal(cameras['wrist_right'])}" in caplog.text
    assert "chest" not in caplog.text
    # Once the file is sound again nothing more is said, and a later fault is said afresh.
    write_plan(station, {"ego": {"enabled": True, **HEAD_CHOICE}})
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        read_plans(station)
        assert caplog.text == ""
        write_plan(station, {"ego": {"enabled": False, "output_size_wh": None}})
        assert read_plans(station) == {}
    assert f"ego: {geometry_refusal({'output_size_wh': None})}" in caplog.text


# --- which camera fills a role ---------------------------------------------------------------------------------


def test_the_launchers_stream_for_a_role_stands_in_where_the_stations_camera_is_not_bridged():
    other = CameraStream("cam_b", "head", "ego", SOURCE, 2, FISHEYE_SIZE, None)
    state = streams(other)
    # The station's camera is not bridged, or the role has none: the stream the launcher took for the role
    # stands in, with the role's plan and lens file the launcher corrected it with.
    assert bridged_stream(state, "ego", HEAD) is other and role_camera(state, "ego", HEAD) == ("cam_b", other)
    assert role_camera(state, "ego", None) == ("cam_b", other)
    # A stream reported without a role is the role's when it is of the camera the station assigns it.
    unnamed = CameraStream(HEAD, "head", None, SOURCE, 2, FISHEYE_SIZE, None)
    assert bridged_stream(streams(unnamed), "ego", HEAD) is unnamed
    assert bridged_stream(streams(unnamed), "wrist_left", WRIST) is None
    assert role_camera(streams(unnamed), "wrist_left", WRIST) == (WRIST, None)
    # One the launcher started as another role is the camera's own stream all the same: the role's lens file
    # follows the camera the station gives the role, and the next start plans it for that camera's picture.
    as_wrist = CameraStream(HEAD, "head", "wrist_left", SOURCE, 2, FISHEYE_SIZE, None)
    assert role_camera(streams(as_wrist), "ego", HEAD) == (HEAD, as_wrist)
    # It does not also stand in for the role it was started as, where the station gives its camera elsewhere.
    assert role_camera(streams(as_wrist), "wrist_left", WRIST, {HEAD}) == (WRIST, None)
    assert role_camera(streams(as_wrist), "wrist_left", WRIST) == (HEAD, as_wrist)
    # Two streams under one role, which only a file written by hand states: the same one at every read.
    twin = CameraStream("cam_a", "spare", "ego", SOURCE, 2, FISHEYE_SIZE, None)
    assert bridged_stream(streams(other, twin), "ego", HEAD) is twin
    assert bridged_stream(streams(twin, other), "ego", HEAD) is twin
    # No report, no stream: the camera is the station's.
    assert role_camera(StreamsState(), "ego", HEAD) == (HEAD, None)


def test_a_role_the_launcher_and_the_station_fill_differently_is_said_and_shown_as_the_launcher_has_it(station):
    other = CameraStream("cam_b", "head", "ego", SOURCE, 2, FISHEYE_SIZE, None)
    state = streams(other)
    install(station, HEAD_FILE, head_record(camera="cam_b"))
    listing = standing(station, ROLES, state)
    head = listing["cameras"][0]
    assert (head["camera"], head["problems"]) == ("cam_b", [])
    assert head["stream"] == {
        "source_size_wh": list(SOURCE),
        "divisor": 2,
        "published_size_wh": list(FISHEYE_SIZE),
    }
    assert listing["notes"] == [
        "The launcher takes camera 'cam_b' for the head camera and applies that role's correction to it, and the "
        "station's roles give the head camera to camera 'head_camera'. The rectification tool shows the "
        "launcher's camera for the role. Start the capture stack again to apply the station's roles."
    ]
    assert listing["notes"] == [
        ROLE_DISAGREES_NOTE.format(bridged="'cam_b'", phrase=ROLE_PHRASES["ego"], assigned="camera 'head_camera'")
    ]
    # A lens solved for the station's camera is another camera's lens to the stream the launcher corrects.
    install(station, HEAD_FILE, head_record())
    assert standing(station, ROLES, state)["cameras"][0]["problems"] == [
        "head_camera_intrinsics.json was solved for camera 'head_camera', and 'cam_b' fills the role now; "
        "calibrate this camera to replace it"
    ]
    # A role the station gives to no camera, and the launcher bridges all the same.
    unassigned = [("ego", None), ("wrist_left", WRIST), ("wrist_right", None)]
    assert station_notes(unassigned, state) == [
        ROLE_DISAGREES_NOTE.format(bridged="'cam_b'", phrase="head camera", assigned="no camera")
    ]
    assert standing(station, unassigned, state)["cameras"][0]["camera"] == "cam_b"
    # Where they agree, and for a role the launcher bridges no camera as, nothing is said.
    assert station_notes(ROLES, streams(head_stream())) == []


async def test_the_tool_previews_and_saves_for_the_camera_the_launcher_bridges_as_the_role(station, output):
    other = CameraStream("cam_b", "head", "ego", SOURCE, 2, FISHEYE_SIZE, None)
    install(station, HEAD_FILE, head_record(camera="cam_b"))
    service, host = tool(station, output, streams(other))
    host.live["cam_b"] = jpeg_of(smooth_image(FISHEYE_SIZE))
    listing = await service.listing()
    assert (listing["cameras"][0]["camera"], listing["cameras"][0]["preview_source"]) == ("cam_b", "live")
    assert (await service.preview({"role": "ego", **HEAD_CHOICE}))["source"] == "live"
    saved = await service.save_plan({"cameras": {"ego": {"enabled": True, **HEAD_CHOICE}}})
    assert saved["cameras"][0]["plan"] == {"enabled": True, **HEAD_CHOICE} and saved["restart_needed"] is True
    # The station gives the role no camera at all: the launcher's is still the one previewed.
    host.roles["ego"] = None
    assert (await service.preview({"role": "ego", **HEAD_CHOICE}))["source"] == "live"


# --- planning as the launcher plans ---------------------------------------------------------------------------


def test_a_plan_is_made_for_the_picture_the_bridge_receives_with_the_divisor_the_calibration_declares():
    stamped = intrinsics_from_record(head_record(), HEAD_FILE)
    assert declared_divisor(stamped) == 2
    # Without the launcher's word the calibration's own declaration says which picture it is for.
    assert planning_source(stamped, None) == (SOURCE, 2)
    assert planning_source(stamped, CameraStream(HEAD, None, None, None, None, None, None)) == (SOURCE, 2)
    # The launcher's word on what the bridge receives is the picture that will be corrected.
    other = CameraStream(HEAD, "head", "ego", (1920, 1080), 2, (960, 540), None)
    assert planning_source(stamped, other) == ((1920, 1080), 2)
    for stamp in (None, {}, [2], {"source_size_wh": list(SOURCE)}):
        plain = intrinsics_from_record(fisheye_record(stream=stamp), HEAD_FILE)
        assert declared_divisor(plain) == 1 and planning_source(plain, None) == (FISHEYE_SIZE, 1)


@pytest.mark.parametrize("declared", [0, -2, True, 2.0, "2", None, [2]])
async def test_a_stamp_that_declares_no_whole_divisor_is_refused_as_the_launcher_refuses_it(
    station, output, declared
):
    # Handed to the planner as the file states it, which is what the launcher does: never read as no stamp.
    record = head_record(stream={"divisor": declared, "source_size_wh": list(SOURCE)})
    install(station, HEAD_FILE, record)
    assert declared_divisor(intrinsics_from_record(record, HEAD_FILE)) is declared
    for state in (StreamsState(), streams(head_stream())):
        head = standing(station, ROLES, state)["cameras"][0]
        assert head["problems"] == [
            "the calibration's stream stamp must declare a divisor that is a whole number of at least 1"
        ]
        service, host = tool(station, output, state)
        host.live[HEAD] = jpeg_of(smooth_image(FISHEYE_SIZE))
        planners = "the calibration divisor must be a whole number of at least 1"
        await refused(service.preview({"role": "ego", **HEAD_CHOICE}), 409, planners)
        refusal = await refused(service.save_plan({"cameras": {"ego": {"enabled": True, **HEAD_CHOICE}}}), 409)
        assert (refusal.detail, refusal.extra) == (planners, {"role": "ego"})


# --- the listing ----------------------------------------------------------------------------------------------


def test_with_nothing_installed_saved_or_applied_every_role_is_listed_and_nothing_waits(station):
    listing = standing(station, ROLES, streams(head_stream()))
    assert listing["restart_needed"] is False
    assert restarts_waiting(station, ROLES, streams(head_stream())) == dict.fromkeys(
        ("ego", "wrist_left", "wrist_right"), False
    )
    assert (listing["plan_file_usable"], listing["streams_reported"], listing["notes"]) == (True, True, [])
    assert sorted(listing) == [
        "cameras",
        "notes",
        "plan_file_usable",
        "restart_needed",
        "streams",
        "streams_reported",
    ]
    stream = {"source_size_wh": list(SOURCE), "divisor": 2, "published_size_wh": list(FISHEYE_SIZE)}
    assert listing["cameras"] == [
        {
            "role": role,
            "camera": camera,
            "intrinsics_file": name,
            "installed": False,
            "model": None,
            "problems": [],
            "plan": None,
            "applied": None,
            "stream": stream if camera == HEAD else None,
            "started_as": "ego" if camera == HEAD else None,
            "plan_problem": None,
            "warnings": [],
            "restart_needed": False,
        }
        for (role, camera), name in zip(
            ROLES, (HEAD_FILE, WRIST_FILE, "right_wrist_camera_intrinsics.json"), strict=True
        )
    ]


def test_without_the_launchers_report_nothing_is_said_to_wait_and_a_note_says_what_cannot_be_told(
    station, tmp_path
):
    install(station, HEAD_FILE, head_record())
    write_plan(station, {"ego": {"enabled": True, **HEAD_CHOICE}})
    # A backend started by hand was named no report: what this run applies is not known, so nothing is promised.
    listing = standing(station, ROLES, StreamsState())
    assert (listing["streams_reported"], listing["restart_needed"]) == (False, False)
    assert listing["notes"] == [STREAMS_UNKNOWN_NOTE]
    assert [row["restart_needed"] for row in listing["cameras"]] == [False, False, False]
    assert not streams_reported(StreamsState())
    # A report that names no camera is one all the same: that run bridges none, and it is known to.
    bridging_none = StreamsState(path=tmp_path / "streams_state.json")
    assert streams_reported(bridging_none) and streams_reported(streams(head_stream()))
    listing = standing(station, ROLES, bridging_none)
    assert (listing["streams_reported"], listing["restart_needed"], listing["notes"]) == (True, False, [])


def test_each_bridged_camera_is_listed_as_corrected_or_as_received_whatever_role_it_has(station):
    applied = launcher_applied(head_record(), SOURCE, HEAD_CHOICE)
    # One corrected, one bridged as received, one bridged under no camera role at all.
    received = CameraStream(WRIST, "left_wrist", "wrist_left", (640, 480), 2, (320, 240), None)
    unassigned = CameraStream("spare_camera", "spare", None, (640, 480), 2, (320, 240), None)
    state = streams(head_stream(applied), received, unassigned)
    said = {HEAD: {"corrected": True}, WRIST: {"corrected": False}, "spare_camera": {"corrected": False}}
    assert camera_streams(state) == said
    # No station role names any of them, and the listing still says the same of each.
    unfilled = [("ego", None), ("wrist_left", None), ("wrist_right", None)]
    assert standing(station, unfilled, state)["streams"] == said
    assert camera_streams(streams(head_stream())) == {HEAD: {"corrected": False}}


def test_a_saved_correction_this_run_did_not_start_with_is_never_listed_as_corrected(station, tmp_path):
    install(station, HEAD_FILE, head_record())
    write_plan(station, {"ego": {"enabled": True, **HEAD_CHOICE}})
    # Saved and switched on, and the run publishes the camera as received: it waits for the next start.
    listing = standing(station, ROLES, streams(head_stream()))
    assert listing["cameras"][0]["plan"]["enabled"] is True
    assert listing["streams"] == {HEAD: {"corrected": False}}
    # Without the launcher's report, and with one that could not be read, nothing is said of any camera.
    assert standing(station, ROLES, StreamsState())["streams"] == {}
    unknown = UnreadStreams(path=tmp_path / "streams_state.json", problem="streams_state.json is not valid JSON")
    assert standing(station, ROLES, unknown)["streams"] == {}
    # A report that names no camera bridges none: a camera CaptureServer opens itself is not in it.
    assert standing(station, ROLES, StreamsState(path=tmp_path / "streams_state.json"))["streams"] == {}
    held = UnreadStreams(cameras={HEAD: head_stream(launcher_applied(head_record(), SOURCE, HEAD_CHOICE))})
    assert camera_streams(held) == {}


def test_a_report_that_could_not_be_read_is_said_first_and_alone_and_nothing_is_promised(station, tmp_path):
    install(station, HEAD_FILE, head_record())
    write_plan(station, {"ego": {"enabled": True, **HEAD_CHOICE}})
    unknown = UnreadStreams(path=tmp_path / "streams_state.json", problem="streams_state.json is not valid JSON")
    listing = standing(station, ROLES, unknown)
    # The launcher named a file, and that is not a report: nothing is known of any camera of this run.
    assert not streams_reported(unknown)
    assert (listing["streams_reported"], listing["restart_needed"]) == (False, False)
    assert listing["notes"] == [STREAMS_UNREAD_NOTE]
    assert STREAMS_UNREAD_NOTE == (
        "The launcher's report of this run's camera streams could not be read, so what this run applies to each "
        "camera is unknown and no take is recorded. Start the capture stack again."
    )
    assert [(row["stream"], row["applied"], row["restart_needed"]) for row in listing["cameras"]] == [
        (None, None, False)
    ] * 3
    # Nothing else about the run can be told without the report, so nothing else is said of it.
    assert station_notes(ROLES, UnreadStreams(no_rectify=True)) == [STREAMS_UNREAD_NOTE]


async def test_a_run_that_cannot_say_whether_it_corrects_a_camera_previews_on_no_live_picture(
    station, output, tmp_path
):
    install(station, HEAD_FILE, head_record())
    service, host = tool(station, output, UnreadStreams(path=tmp_path / "streams_state.json"))
    # The live picture may be the corrected one: corrected again, it would be shown as what the camera sends.
    host.live[HEAD] = jpeg_of(smooth_image(FISHEYE_SIZE))
    assert (await service.listing())["cameras"][0]["preview_source"] is None
    await refused(service.preview({"role": "ego", **HEAD_CHOICE}), 409, NO_PICTURE)
    # A take that says of itself that it was recorded as received serves.
    write_take(output / "session_a" / "episode_0", HEAD, smooth_image(FISHEYE_SIZE))
    assert (await service.preview({"role": "ego", **HEAD_CHOICE}))["source"] == "take"


def test_a_saved_choice_the_planner_now_refuses_is_said_with_its_card_and_waits_for_no_restart(station):
    install(station, HEAD_FILE, head_record())
    # Saved under another calibration, or written by hand: the planner refuses it for this lens.
    wide = {"enabled": True, **HEAD_CHOICE, "balance": 1.0}
    write_plan(station, {"ego": wide})
    state = streams(head_stream())
    listing = standing(station, ROLES, state)
    head = listing["cameras"][0]
    # In the planner's own sentence, which is the one the launcher refuses to start with.
    assert head["plan_problem"] == planners_refusal(head_record(), SOURCE, wide)
    # Not among the calibration's problems: the lens is sound, and the controls that change the choice stay.
    assert (head["problems"], head["warnings"], head["plan"]) == ([], [], wide)
    # The launcher will not start on it, so no start applies it.
    assert head["restart_needed"] is False and listing["restart_needed"] is False
    assert restarts_waiting(station, ROLES, state)["ego"] is False
    # Switched off it corrects nothing, and nothing is asked of the planner.
    write_plan(station, {"ego": {**wide, "enabled": False}})
    head = standing(station, ROLES, state)["cameras"][0]
    assert head["plan_problem"] is None and head["restart_needed"] is False
    # A choice it takes has no problem, and waits for the start that applies it.
    write_plan(station, {"ego": {"enabled": True, **HEAD_CHOICE}})
    head = standing(station, ROLES, state)["cameras"][0]
    assert head["plan_problem"] is None and head["restart_needed"] is True
    # While the run applies an earlier choice, a refused one still stops the next start, and nothing waits.
    applied = streams(head_stream(launcher_applied(head_record(), SOURCE, HEAD_CHOICE)))
    write_plan(station, {"ego": wide})
    head = standing(station, ROLES, applied)["cameras"][0]
    assert head["plan_problem"] is not None and head["applied"]["plan_matches"] is False
    assert head["restart_needed"] is False


def test_the_planner_is_asked_about_a_saved_choice_once_until_what_it_was_asked_about_changes(
    station, monkeypatch
):
    install(station, HEAD_FILE, head_record())
    write_plan(station, {"ego": {"enabled": True, **HEAD_CHOICE}})
    state = streams(head_stream())
    asked = []
    real = rectification_service.plan_rectification

    def counted(*arguments, **options):
        asked.append(arguments[1])
        return real(*arguments, **options)

    monkeypatch.setattr(rectification_service, "plan_rectification", counted)
    # The listing and the overview ask at every read, and a plan is costly to make.
    for _ in range(3):
        assert standing(station, ROLES, state)["cameras"][0]["plan_problem"] is None
    assert len(asked) == 1
    # Another choice, another calibration file and another picture are each asked about afresh.
    wide = {"enabled": True, **HEAD_CHOICE, "balance": 1.0}
    write_plan(station, {"ego": wide})
    assert standing(station, ROLES, state)["cameras"][0]["plan_problem"] is not None
    assert standing(station, ROLES, state)["cameras"][0]["plan_problem"] is not None
    assert len(asked) == 2
    install(station, HEAD_FILE, head_record(calibrated_at="2026-05-01T09:00:00+00:00"))
    standing(station, ROLES, state)
    assert len(asked) == 3
    standing(station, ROLES, StreamsState())
    standing(station, ROLES, StreamsState())
    assert len(asked) == 4
    # A calibration with reasons of its own is not planned from at all: they say why no plan can be made.
    install(station, HEAD_FILE, head_record(rms_calibrate_camera=0.9))
    head = standing(station, ROLES, state)["cameras"][0]
    assert head["problems"] and head["plan_problem"] is None and len(asked) == 4
    # Another station's directory is another answer.
    elsewhere = station.parent / "elsewhere"
    install(elsewhere, HEAD_FILE, head_record(calibrated_at="2026-05-01T09:00:00+00:00"))
    write_plan(elsewhere, {"ego": wide})
    assert standing(elsewhere, ROLES, state)["cameras"][0]["plan_problem"] is not None and len(asked) == 5


def test_a_run_started_with_rectification_switched_off_says_so_and_a_saved_choice_still_waits(station, tmp_path):
    install(station, HEAD_FILE, head_record())
    write_plan(station, {"ego": {"enabled": True, **HEAD_CHOICE}})
    state = StreamsState(cameras={HEAD: head_stream()}, path=tmp_path / "streams_state.json", no_rectify=True)
    listing = standing(station, ROLES, state)
    # The stream is bridged and its switched-on choice is not applied: a start without the option applies it.
    assert listing["restart_needed"] is True and listing["cameras"][0]["restart_needed"] is True
    assert listing["notes"] == [RECTIFICATION_OFF_NOTE]
    assert RECTIFICATION_OFF_NOTE == (
        "This run was started with rectification switched off: saved corrections are not applied until the "
        "capture stack is started without that option."
    )
    assert STREAMS_UNKNOWN_NOTE == (
        "This tool cannot tell what this run applies: the backend was given no report of the camera streams, as "
        "when it is not started by the launcher."
    )


def test_a_correction_applied_from_what_is_saved_and_installed_matches_both_and_nothing_waits(station):
    install(station, HEAD_FILE, head_record())
    write_plan(station, {"ego": {"enabled": True, **HEAD_CHOICE}})
    applied = launcher_applied(head_record(), SOURCE, HEAD_CHOICE)
    listing = standing(station, ROLES, streams(head_stream(applied)))
    head = listing["cameras"][0]
    assert (head["installed"], head["model"], head["problems"]) == (True, "fisheye", [])
    assert head["plan"] == {"enabled": True, **HEAD_CHOICE}
    assert head["stream"] == {"source_size_wh": list(SOURCE), "divisor": 1, "published_size_wh": [960, 720]}
    assert head["applied"] == {
        "plan_matches": True,
        "calibration_matches": True,
        "output_size_wh": [960, 720],
        "balance": 0.0,
        "fov_scale": 1.0,
        # Fitted from the balance and the scale: no matrix was stated.
        "explicit_K": False,
        "K": None,
        "oversample": 1,
        "outside_share": 0.0,
        "field_of_view_deg": applied["field_of_view_deg"],
    }
    assert listing["restart_needed"] is False
    json.dumps(listing, allow_nan=False)


@pytest.mark.parametrize(
    ("saved", "matches"),
    [
        ({"enabled": True, **HEAD_CHOICE, "balance": 0.25, "allow_border": True}, False),
        ({"enabled": True, **HEAD_CHOICE, "fov_scale": 0.9}, False),
        ({"enabled": True, **HEAD_CHOICE, "output_size_wh": [640, 480]}, False),
        ({"enabled": True, **HEAD_CHOICE, "allow_border": True}, False),
        ({"enabled": True, **HEAD_CHOICE, "K": STATED_K}, False),
        ({"enabled": True, **HEAD_CHOICE, "oversample": 2}, False),
        # Switched off, or never saved: what the run applies is not what is asked for.
        ({"enabled": False, **HEAD_CHOICE}, False),
        (None, False),
    ],
)
def test_a_saved_choice_that_is_not_what_the_run_applied_waits_for_a_restart(station, saved, matches):
    install(station, HEAD_FILE, head_record())
    if saved is not None:
        write_plan(station, {"ego": saved})
    applied = launcher_applied(head_record(), SOURCE, HEAD_CHOICE)
    listing = standing(station, ROLES, streams(head_stream(applied)))
    head = listing["cameras"][0]
    assert head["applied"]["plan_matches"] is matches and head["applied"]["calibration_matches"] is True
    assert listing["restart_needed"] is True


def test_a_matrix_stated_outright_matches_when_it_is_the_one_applied(station):
    record = good_record(camera=WRIST)
    install(station, WRIST_FILE, record)
    choice = {**SMALL_CHOICE, "K": STATED_K, "allow_border": True}
    applied = launcher_applied(record, (640, 480), choice, WRIST_FILE)
    stream = CameraStream(WRIST, "wrist", "wrist_left", (640, 480), 1, (640, 480), applied)
    write_plan(station, {"wrist_left": {"enabled": True, **choice}})
    wrist = standing(station, ROLES, streams(stream))["cameras"][1]
    # The balance and the scale took no part in a stated view, and its record carries none.
    assert (wrist["applied"]["plan_matches"], wrist["applied"]["balance"], wrist["applied"]["fov_scale"]) == (
        True,
        None,
        None,
    )
    # What it carries is that the view was stated, and the matrix, as the plan entry carries it.
    assert (wrist["applied"]["explicit_K"], wrist["applied"]["K"]) == (True, STATED_K)
    assert wrist["applied"]["K"] == wrist["plan"]["K"]
    other = [[410.0, 0.0, 319.5], [0.0, 410.0, 239.5], [0.0, 0.0, 1.0]]
    write_plan(station, {"wrist_left": {"enabled": True, **choice, "K": other}})
    assert standing(station, ROLES, streams(stream))["cameras"][1]["applied"]["plan_matches"] is False
    # A stated view and a fitted one are different choices though every other value agrees.
    write_plan(station, {"wrist_left": {"enabled": True, **choice, "K": None}})
    assert standing(station, ROLES, streams(stream))["cameras"][1]["applied"]["plan_matches"] is False


def test_a_calibration_replaced_since_the_run_started_no_longer_matches_what_was_applied(station):
    write_plan(station, {"ego": {"enabled": True, **HEAD_CHOICE}})
    applied = launcher_applied(head_record(), SOURCE, HEAD_CHOICE)
    state = streams(head_stream(applied))
    # The same lens written out again, with other provenance, is the same calibration.
    install(station, HEAD_FILE, head_record(calibrated_at="2026-05-01T09:00:00+00:00", rms_calibrate_camera=0.3))
    assert standing(station, ROLES, state)["restart_needed"] is False
    for replaced, waits in (
        (head_record(dist_coeffs=[0.021, -0.005, 0.001, 0.0002]), True),
        # The same numbers declared against another divisor are a calibration of another picture, and one the
        # launcher will not start on: a restart applies nothing of it.
        (head_record(stream=None), False),
        ("{not json", False),
    ):
        install(station, HEAD_FILE, replaced)
        listing = standing(station, ROLES, state)
        head = listing["cameras"][0]
        assert (head["applied"]["plan_matches"], head["applied"]["calibration_matches"]) == (True, False)
        assert (head["restart_needed"], listing["restart_needed"]) == (waits, waits)
        assert bool(head["problems"]) is not waits
    # With no calibration installed at all nothing matches either, and the launcher will not start on that.
    (station / HEAD_FILE).unlink()
    head = standing(station, ROLES, state)["cameras"][0]
    assert head["applied"]["calibration_matches"] is False and head["restart_needed"] is False
    # Switched off, the same station starts: the next start stops correcting the camera.
    write_plan(station, {"ego": {"enabled": False, **HEAD_CHOICE}})
    assert standing(station, ROLES, state)["cameras"][0]["restart_needed"] is True


def test_a_choice_saved_and_not_applied_waits_and_one_switched_off_does_not(station):
    install(station, HEAD_FILE, head_record())
    # The run was started without rectification: the stream is known, and published as received.
    state = streams(head_stream())
    write_plan(station, {"ego": {"enabled": True, **HEAD_CHOICE}})
    listing = standing(station, ROLES, state)
    head = listing["cameras"][0]
    assert head["applied"] is None and listing["restart_needed"] is True
    assert head["stream"] == {
        "source_size_wh": list(SOURCE),
        "divisor": 2,
        "published_size_wh": list(FISHEYE_SIZE),
    }
    write_plan(station, {"ego": {"enabled": False, **HEAD_CHOICE}})
    assert standing(station, ROLES, state)["restart_needed"] is False
    # A camera the launcher does not bridge never waits: its choice is saved, and no start applies it.
    install(station, WRIST_FILE, good_record(camera=WRIST))
    write_plan(station, {"wrist_left": {"enabled": True, **SMALL_CHOICE}})
    listing = standing(station, ROLES, state)
    wrist = listing["cameras"][1]
    assert (wrist["stream"], wrist["problems"], wrist["restart_needed"]) == (None, [], False)
    assert listing["restart_needed"] is False and listing["streams_reported"] is True
    # A switched-on choice whose calibration cannot be corrected with stops the next start: nothing waits for it.
    install(station, HEAD_FILE, head_record(rms_calibrate_camera=0.9))
    write_plan(station, {"ego": {"enabled": True, **HEAD_CHOICE}})
    head = standing(station, ROLES, state)["cameras"][0]
    assert head["problems"] and head["applied"] is None and head["restart_needed"] is False


def test_what_the_launcher_wrote_reaches_the_page_only_as_numbers_a_reply_can_carry(station):
    by_hand = {
        "image_size_wh": [960, "720"],
        "balance": float("nan"),
        "fov_scale": True,
        "outside_share": 10**400,
        "field_of_view_deg": [113.0, float("inf")],
        "calibration": "head",
    }
    listing = standing(station, ROLES, streams(head_stream({**by_hand, "image_size_wh": [960, 720]})))
    applied = listing["cameras"][0]["applied"]
    assert applied == {
        "plan_matches": False,
        "calibration_matches": False,
        "output_size_wh": [960, 720],
        "balance": None,
        "fov_scale": None,
        "explicit_K": False,
        "K": None,
        "oversample": 1,
        "outside_share": None,
        "field_of_view_deg": None,
    }
    json.dumps(listing, allow_nan=False)
    odd = CameraStream(HEAD, "head", "ego", SOURCE, 1, None, by_hand)
    assert standing(station, ROLES, streams(odd))["cameras"][0]["applied"]["output_size_wh"] is None


@pytest.mark.parametrize(
    ("record", "stated", "matrix"),
    [
        ({"explicit_K": True, "K": STATED_K}, True, STATED_K),
        # Whole numbers are numbers too, and are sent as the file has them.
        (
            {"explicit_K": True, "K": [[400, 0, 320], [0, 400, 240], [0, 0, 1]]},
            True,
            [[400, 0, 320], [0, 400, 240], [0, 0, 1]],
        ),
        # A view fitted from a balance has a camera matrix too, and it is not a stated one.
        ({"explicit_K": False, "K": STATED_K}, False, None),
        ({"K": STATED_K}, False, None),
        ({"explicit_K": "yes", "K": STATED_K}, False, None),
        # Stated, by the record's own word, with a matrix no reply can carry: said as stated, without numbers.
        ({"explicit_K": True}, True, None),
        ({"explicit_K": True, "K": "3x3"}, True, None),
        ({"explicit_K": True, "K": [[400.0, 0.0, 319.5], [0.0, 400.0, 239.5]]}, True, None),
        ({"explicit_K": True, "K": [[400.0, 0.0], [0.0, 400.0, 239.5], [0.0, 0.0, 1.0]]}, True, None),
        ({"explicit_K": True, "K": [[400.0, 0.0, 319.5], "row", [0.0, 0.0, 1.0]]}, True, None),
        (
            {"explicit_K": True, "K": [[float("nan"), 0.0, 319.5], [0.0, 400.0, 239.5], [0.0, 0.0, 1.0]]},
            True,
            None,
        ),
        ({"explicit_K": True, "K": [[10**400, 0.0, 319.5], [0.0, 400.0, 239.5], [0.0, 0.0, 1.0]]}, True, None),
        ({"explicit_K": True, "K": [[True, 0.0, 319.5], [0.0, 400.0, 239.5], [0.0, 0.0, 1.0]]}, True, None),
    ],
    ids=[
        "stated",
        "whole-numbers",
        "fitted",
        "unsaid",
        "not-a-bool",
        "no-matrix",
        "text",
        "two-rows",
        "short-row",
        "row-of-text",
        "nan",
        "too-large",
        "bool-entry",
    ],
)
def test_what_the_run_applied_says_whether_its_view_was_stated_and_carries_the_matrix_when_it_can(
    station, record, stated, matrix
):
    applied = {"image_size_wh": [640, 480], **record}
    shown = standing(station, ROLES, streams(head_stream(applied)))["cameras"][0]["applied"]
    assert (shown["explicit_K"], shown["K"]) == (stated, matrix)
    json.dumps(shown, allow_nan=False)


def test_every_reason_a_calibration_cannot_be_corrected_with_is_listed_one_sentence_each(station):
    install(station, HEAD_FILE, head_record(rms_calibrate_camera=0.82, charuco_squares=None, camera="cam_a"))
    # Four coefficients and no word of the model: never taken for a fisheye by their count.
    install(station, WRIST_FILE, good_record(model=None))
    rows = standing(station, ROLES, StreamsState())["cameras"]
    assert rows[0]["installed"] is True and rows[0]["model"] == "fisheye"
    assert rows[0]["problems"] == [
        "the solve error is 0.82 px, and rectification needs one under 0.5 px",
        "the calibration does not record a ChArUco board, so how it was made is unknown",
        "head_camera_intrinsics.json was solved for camera 'cam_a', and 'head_camera' fills the role now; "
        "calibrate this camera to replace it",
    ]
    # A file that names no model is read as the radial-tangential one and still says none: it is refused.
    assert rows[1]["installed"] is True and rows[1]["model"] is None
    assert rows[1]["problems"] == ["the calibration does not say which lens model it was solved with"]


def test_a_calibration_file_that_cannot_be_read_is_a_reason_of_its_row_and_not_a_failed_listing(station):
    install(station, HEAD_FILE, {"K": "nonsense"})
    # The file's reader takes any whole number for a picture size, and the gates cannot measure a lens over one
    # that no float can hold.
    install(station, WRIST_FILE, good_record(image_size_wh=[10**400, 480]))
    rows = standing(station, ROLES, StreamsState())["cameras"]
    assert (rows[0]["installed"], rows[0]["model"]) == (True, None)
    assert rows[0]["problems"] == ["head_camera_intrinsics.json: K is not numeric"]
    assert rows[1]["problems"] == [f"left_wrist_camera_intrinsics.json: {TOO_LARGE}"]
    assert rows[1]["model"] == "pinhole"
    # Such a number anywhere else in the file is the gates' to refuse, in their words.
    unmeasured = good_record(rms_calibrate_camera=10**400)
    install(station, WRIST_FILE, unmeasured)
    said = rectification_problems(unmeasured)
    assert said and standing(station, ROLES, StreamsState())["cameras"][1]["problems"] == said


def test_a_picture_size_no_float_can_hold_is_a_reason_of_its_row_in_a_run_that_corrects_the_camera_too(station):
    write_plan(station, {"ego": {"enabled": True, **HEAD_CHOICE}})
    state = streams(head_stream(launcher_applied(head_record(), SOURCE, HEAD_CHOICE)))
    install(station, HEAD_FILE, head_record(image_size_wh=[10**400, 496]))
    # Held against the calibration the run's correction was built from without the listing failing on it.
    head = standing(station, ROLES, state)["cameras"][0]
    assert head["problems"] == [f"{HEAD_FILE}: {TOO_LARGE}"]
    assert (head["applied"]["calibration_matches"], head["restart_needed"]) == (False, False)


def test_a_calibration_that_is_not_for_the_picture_the_bridge_receives_says_both_sizes(station):
    install(station, HEAD_FILE, head_record())
    other = CameraStream(HEAD, "head", "ego", (1920, 1080), 2, (960, 540), None)
    head = standing(station, ROLES, streams(other))["cameras"][0]
    assert head["problems"] == [
        "the calibration was solved at 640x496, which is not the 1920x1080 picture the camera bridge receives "
        "divided by 2"
    ]
    # A calibration that declares no divisor must be of the received picture itself.
    install(station, HEAD_FILE, head_record(stream=None))
    head = standing(station, ROLES, streams(head_stream()))["cameras"][0]
    assert head["problems"] == [
        "the calibration was solved at 640x496, which is not the 1280x992 picture the camera bridge receives"
    ]
    install(station, HEAD_FILE, head_record())
    assert standing(station, ROLES, streams(head_stream()))["cameras"][0]["problems"] == []


# --- a picture to preview on ----------------------------------------------------------------------------------


async def test_a_listing_with_a_live_picture_of_every_camera_does_not_walk_the_recording_output(
    station, output, monkeypatch
):
    """The listing is read whenever the tool is open. With nothing to look for, the output, which grows by a
    directory with every take, is left alone."""
    write_take(output / "session_a" / "episode_0", HEAD, smooth_image((64, 48)))
    walked = []
    walk = rectification_service._episodes
    monkeypatch.setattr(rectification_service, "_episodes", lambda root: walked.append(root) or walk(root))
    service, host = tool(station, output)
    host.live = {camera: b"jpeg" for _role, camera in ROLES if camera is not None}
    listing = await service.listing()
    assert {row["preview_source"] for row in listing["cameras"] if row["camera"] is not None} == {"live"}
    assert walked == []
    assert newest_uncorrected_takes(output, {}) == {} and walked == []
    # One camera without a live picture is looked for, as before.
    del host.live[HEAD]
    assert (await service.listing())["cameras"][0]["preview_source"] == "take"
    assert walked == [output]


def test_the_newest_take_that_holds_a_cameras_video_as_received_is_found_however_sessions_are_grouped(output):
    picture = smooth_image((64, 48))
    assert newest_uncorrected_takes(output, any_size(HEAD, WRIST)) == {}
    old = aged(write_take(output / "session_a" / "episode_0", HEAD, picture), HEAD, 1_000)
    assert newest_uncorrected_takes(output, any_size(HEAD, WRIST)) == {HEAD: old}
    # A studio's dated group lies one level deeper, and the take changed last wins wherever it lies.
    routed = aged(write_take(output / "studio" / "20260304" / "episode_3", HEAD, picture), HEAD, 2_000)
    wrist = aged(write_take(output / "session_a" / "episode_1", WRIST, picture), WRIST, 500)
    assert newest_uncorrected_takes(output, any_size(HEAD, WRIST)) == {HEAD: routed, WRIST: wrist}
    # Deeper than any layout the recorder writes is not looked into.
    aged(write_take(output / "a" / "b" / "c" / "episode_0", HEAD, picture), HEAD, 9_000)
    assert newest_uncorrected_takes(output, any_size(HEAD))[HEAD] == routed
    # An episode directly under the output is one too.
    top = aged(write_take(output / "episode_7", HEAD, picture), HEAD, 3_000)
    assert newest_uncorrected_takes(output, any_size(HEAD))[HEAD] == top


def test_takes_that_are_not_the_cameras_video_as_received_are_passed_over(output):
    picture = smooth_image((64, 48))
    kept = aged(write_take(output / "session_a" / "episode_0", HEAD, picture), HEAD, 1_000)
    # Newer, and none of them a kept take of the picture as received: a take still being written, a copy
    # made from a recording, a hidden directory, a link, a directory with a video and no recorded data.
    aged(write_take(output / "session_a" / "episode_1.pending", HEAD, picture), HEAD, 5_000)
    aged(write_take(output / "session_a_rectified" / "episode_0", HEAD, picture), HEAD, 5_000)
    aged(write_take(output / "session_a_aligned" / "episode_0", HEAD, picture), HEAD, 5_000)
    aged(write_take(output / ".trash" / "episode_0", HEAD, picture), HEAD, 5_000)
    (output / "session_link").symlink_to(output / "session_a_rectified", target_is_directory=True)
    bare = output / "session_a" / "episode_2"
    bare.mkdir()
    (bare / f"{HEAD}.mp4").write_bytes(b"not a take")
    os.utime(bare / f"{HEAD}.mp4", (5_000, 5_000))
    assert newest_uncorrected_takes(output, any_size(HEAD)) == {HEAD: kept}
    # A session recorded corrected is passed over for the cameras it lists, and so is one that cannot say.
    corrected = aged(write_take(output / "session_b" / "episode_0", HEAD, picture), HEAD, 6_000)
    aged(write_take(output / "session_b" / "episode_1", WRIST, picture), WRIST, 6_000)
    record = {"version": 1, "cameras": {HEAD: {"rectified": True}}}
    (corrected.parent / "rectification.json").write_text(json.dumps(record))
    aged(write_take(output / "session_c" / "episode_0", HEAD, picture), HEAD, 7_000)
    (output / "session_c" / "rectification.json").write_text("{not json")
    found = newest_uncorrected_takes(output, any_size(HEAD, WRIST))
    assert found == {HEAD: kept, WRIST: output / "session_b" / "episode_1"}


@pytest.mark.parametrize("name", ["", "../session_a/episode_0/head_camera", "head\x00camera", "a/b"])
def test_a_camera_name_that_is_not_one_file_name_has_no_take(output, name):
    write_take(output / "session_a" / "episode_0", HEAD, smooth_image((64, 48)))
    assert newest_uncorrected_takes(output, any_size(name)) == {}


def test_a_search_for_a_take_gives_up_on_a_tree_that_is_not_a_recording_output(output, monkeypatch):
    for index in range(4):
        write_take(output / f"session_{index}" / "episode_0", HEAD, smooth_image((64, 48)))
    assert HEAD in newest_uncorrected_takes(output, any_size(HEAD))
    # The output itself is the only directory listed: no session below it is opened.
    monkeypatch.setattr(rectification_service, "_MAX_LISTED_DIRECTORIES", 1)
    assert newest_uncorrected_takes(output, any_size(HEAD)) == {}
    # A directory that cannot be listed holds no take to offer, and stops nothing.
    assert newest_uncorrected_takes(output / "absent", any_size(HEAD)) == {}


def test_a_take_is_chosen_by_the_size_of_its_picture_when_one_is_asked_for(output):
    right = aged(write_take(output / "session_a" / "episode_0", HEAD, smooth_image((64, 48))), HEAD, 1_000)
    # Newer, and of another size: a station that changed its picture size since.
    newer = aged(write_take(output / "session_b" / "episode_0", HEAD, smooth_image((32, 24))), HEAD, 2_000)
    assert newest_uncorrected_takes(output, {HEAD: (64, 48)}) == {HEAD: right}
    assert newest_uncorrected_takes(output, {HEAD: (32, 24)}) == {HEAD: newer}
    assert newest_uncorrected_takes(output, {HEAD: None}) == {HEAD: newer}
    assert newest_uncorrected_takes(output, {HEAD: (640, 480)}) == {}
    # Each camera by its own size.
    wrist = write_take(output / "session_a" / "episode_1", WRIST, smooth_image((32, 24)))
    assert newest_uncorrected_takes(output, {HEAD: (64, 48), WRIST: (32, 24)}) == {HEAD: right, WRIST: wrist}


def test_only_so_many_takes_are_opened_for_their_size_in_one_search(output, monkeypatch):
    right = aged(write_take(output / "session_a" / "episode_0", HEAD, smooth_image((64, 48))), HEAD, 1_000)
    for index in range(3):
        aged(
            write_take(output / "session_b" / f"episode_{index}", HEAD, smooth_image((32, 24))),
            HEAD,
            2_000 + index,
        )
    assert newest_uncorrected_takes(output, {HEAD: (64, 48)}) == {HEAD: right}
    # Telling a video's size starts a decoder: past the bound the search ends without the take.
    monkeypatch.setattr(rectification_service, "_MAX_OPENED_TAKES", 3)
    assert newest_uncorrected_takes(output, {HEAD: (64, 48)}) == {}
    opened = []
    monkeypatch.setattr(rectification_service, "_video_size", lambda *asked: opened.append(asked))
    # With no size asked for, no video is opened at all.
    assert HEAD in newest_uncorrected_takes(output, {HEAD: None}) and opened == []


# --- the tool: listing, preview, save -------------------------------------------------------------------------


async def test_the_listing_promises_the_take_the_preview_uses(station, output):
    install(station, HEAD_FILE, head_record())
    service, host = tool(station, output, streams(head_stream()))
    right = aged(write_take(output / "session_a" / "episode_0", HEAD, smooth_image(FISHEYE_SIZE)), HEAD, 1_000)
    # The newest take is of another size than the calibration was solved at: the older one is the camera's
    # picture as its calibration saw it, and both the listing and the preview go by it.
    aged(write_take(output / "session_b" / "episode_0", HEAD, smooth_image((320, 240))), HEAD, 2_000)
    assert (await service.listing())["cameras"][0]["preview_source"] == "take"
    preview = await service.preview({"role": "ego", **HEAD_CHOICE})
    assert (preview["source"], preview["received_size_wh"]) == ("take", list(SOURCE))
    # Without it neither offers a take.
    (right / f"{HEAD}.mp4").unlink()
    assert (await service.listing())["cameras"][0]["preview_source"] is None
    await refused(service.preview({"role": "ego", **HEAD_CHOICE}), 409, NO_PICTURE)


async def test_file_work_and_planning_run_one_at_a_time_on_a_worker_of_their_own(station, output):
    install(station, HEAD_FILE, head_record())
    service, host = tool(station, output, streams(head_stream()))
    host.live[HEAD] = jpeg_of(smooth_image(FISHEYE_SIZE))
    shared_work = []

    class Shared(ThreadPoolExecutor):
        """The executor the recorder converts a take's samples on, noting what it is handed."""

        def submit(self, work, *arguments, **options):
            shared_work.append(work)
            return super().submit(work, *arguments, **options)

    asyncio.get_running_loop().set_default_executor(Shared(max_workers=1))
    assert (await planned(threading.current_thread)).name.startswith("egocap-planning")
    await service.listing()
    await service.preview({"role": "ego", **HEAD_CHOICE})
    await service.save_plan({"cameras": {"ego": {"enabled": True, **HEAD_CHOICE}}})
    # A burst of previews waits its turn on the planning worker, and never holds a thread the recorder needs.
    await asyncio.gather(*(service.preview({"role": "ego", **HEAD_CHOICE}) for _ in range(4)))
    assert shared_work == []
    running, most = [], []

    def work() -> None:
        running.append(1)
        most.append(len(running))
        time.sleep(0.01)
        running.pop()

    await asyncio.gather(*(planned(work) for _ in range(4)))
    assert most == [1, 1, 1, 1]


async def test_the_planning_worker_let_go_drops_what_waits_and_a_later_plan_gets_a_new_worker():
    """When the application stops, plans waiting their turn are not made for nobody, the plan under way is not
    waited for, and an application started later in the process still has a worker."""
    from egocap_web import rectification_service

    started, finish = threading.Event(), threading.Event()

    def under_way() -> str:
        started.set()
        finish.wait(10)
        return threading.current_thread().name

    first = asyncio.ensure_future(planned(under_way))
    await asyncio.to_thread(started.wait, 10)
    waiting = asyncio.ensure_future(planned(lambda: "made for nobody"))
    await asyncio.sleep(0)
    before = rectification_service._PLANNER
    release_planner()
    assert rectification_service._PLANNER is None
    with pytest.raises(asyncio.CancelledError):
        await waiting
    # Let go a second time, with none held, is nothing.
    release_planner()
    assert await planned(lambda: 7) == 7
    assert rectification_service._PLANNER not in (None, before)
    finish.set()
    assert (await first).startswith("egocap-planning")


async def test_an_oversample_is_checked_by_the_planner_saved_listed_and_used_by_the_preview(station, output):
    install(station, HEAD_FILE, head_record())
    service, host = tool(station, output, streams(head_stream()))
    host.live[HEAD] = jpeg_of(smooth_image(FISHEYE_SIZE))
    choice = {**HEAD_CHOICE, "output_size_wh": [320, 240], "oversample": 2}
    plan = launcher_plan(head_record(), SOURCE, choice)
    preview = await service.preview({"role": "ego", **choice})
    # The plan is the launcher's: made at twice the chosen size, then shrunk to it by a box filter.
    assert preview["figures"] == json.loads(json.dumps(plan.figures()))
    assert (preview["figures"]["oversample"], preview["figures"]["table_size_wh"]) == (2, [640, 480])
    assert preview["warnings"] == list(plan.warnings)
    # The corrected picture shown is the one published and recorded: the size the operator chose.
    assert preview["corrected_size_wh"] == [320, 240]
    assert image_of(preview["tiles"]["corrected"]).shape == (240, 320, 3)
    # A request that does not name it asks for one pass, as every request did before the key existed.
    unnamed = {key: value for key, value in choice.items() if key != "oversample"}
    plain = await service.preview({"role": "ego", **unnamed})
    assert (plain["figures"]["oversample"], plain["figures"]["table_size_wh"]) == (1, [320, 240])
    # The one pass skips source pixels there, and the planner names the oversample that cures it.
    assert (
        plain["figures"]["suggested_oversample"]
        == launcher_plan(head_record(), SOURCE, unnamed).suggested_oversample
    )
    assert plain["warnings"] == list(launcher_plan(head_record(), SOURCE, unnamed).warnings)
    # Saved and listed with the rest of the choice, and written to the plan file the launcher reads.
    listing = await service.save_plan({"cameras": {"ego": {"enabled": True, **choice}}})
    assert listing["cameras"][0]["plan"] == {"enabled": True, **choice}
    assert json.loads(plan_path(station).read_text())["cameras"]["ego"]["oversample"] == 2
    listing = await service.save_plan({"cameras": {"ego": {"enabled": True, **unnamed}}})
    assert listing["cameras"][0]["plan"] == {"enabled": True, **unnamed, "oversample": 1}
    before = plan_path(station).read_bytes()
    # What the planner does not take for one is refused in its words, by the preview and by the save.
    for unusable in (0, -1, True, "2", 1.5, 10**400, 9, 16):
        asked = {**choice, "oversample": unusable}
        said = geometry_refusal(asked)
        await refused(service.preview({"role": "ego", **asked}), 409, said)
        refusal = await refused(service.save_plan({"cameras": {"ego": {"enabled": True, **asked}}}), 409, said)
        assert refusal.extra == {"role": "ego"} and plan_path(station).read_bytes() == before


def test_an_oversample_the_run_applied_is_listed_and_held_against_the_one_saved(station):
    install(station, HEAD_FILE, head_record())
    choice = {**HEAD_CHOICE, "output_size_wh": [320, 240], "oversample": 2}
    applied = launcher_applied(head_record(), SOURCE, choice)
    state = streams(head_stream(applied))
    write_plan(station, {"ego": {"enabled": True, **choice}})
    head = standing(station, ROLES, state)["cameras"][0]
    assert (head["applied"]["oversample"], head["applied"]["plan_matches"]) == (2, True)
    assert head["applied"]["output_size_wh"] == [320, 240] and head["restart_needed"] is False
    # The bridge divides the table's picture by the oversample, which the launcher reports as the divisor.
    assert head["stream"] == {"source_size_wh": list(SOURCE), "divisor": 2, "published_size_wh": [320, 240]}
    write_plan(station, {"ego": {"enabled": True, **choice, "oversample": 1}})
    head = standing(station, ROLES, state)["cameras"][0]
    assert head["applied"]["plan_matches"] is False and head["restart_needed"] is True
    # A record written before the key existed was made in one pass.
    unstated = {key: value for key, value in applied.items() if key != "oversample"}
    head = standing(station, ROLES, streams(head_stream(unstated)))["cameras"][0]
    assert (head["applied"]["oversample"], head["applied"]["plan_matches"]) == (1, True)


async def test_the_listing_says_where_each_roles_preview_picture_would_come_from(station, output):
    service, host = tool(station, output)
    host.live[WRIST] = jpeg_of(smooth_image())
    listing = await service.listing()
    assert host.refreshed == 1
    assert [row["preview_source"] for row in listing["cameras"]] == [None, "live", None]
    write_take(output / "session_a" / "episode_0", HEAD, smooth_image(FISHEYE_SIZE))
    # A live picture is preferred to a take; a role no camera fills has neither.
    write_take(output / "session_a" / "episode_1", WRIST, smooth_image())
    listing = await service.listing()
    assert [row["preview_source"] for row in listing["cameras"]] == ["take", "live", None]
    assert sorted(listing) == [
        "cameras",
        "notes",
        "plan_file_usable",
        "restart_needed",
        "streams",
        "streams_reported",
    ]
    assert sorted(listing["cameras"][0]) == [
        "applied",
        "camera",
        "installed",
        "intrinsics_file",
        "model",
        "plan",
        "plan_problem",
        "preview_source",
        "problems",
        "restart_needed",
        "role",
        "started_as",
        "stream",
        "warnings",
    ]
    json.dumps(listing, allow_nan=False)


async def test_a_camera_corrected_in_this_run_is_never_previewed_from_its_live_picture(station, output):
    install(station, HEAD_FILE, head_record())
    write_plan(station, {"ego": {"enabled": True, **HEAD_CHOICE}})
    applied = launcher_applied(head_record(), SOURCE, HEAD_CHOICE)
    service, host = tool(station, output, streams(head_stream(applied)))
    # The live picture of a corrected camera is the corrected one: corrected again, it would be shown as received.
    host.live[HEAD] = jpeg_of(smooth_image((960, 720)))
    assert (await service.listing())["cameras"][0]["preview_source"] is None
    await refused(service.preview({"role": "ego", **HEAD_CHOICE}), 409, NO_PICTURE)
    # A take that holds the camera as received serves, as for a camera with no live picture at all.
    write_take(output / "session_a" / "episode_0", HEAD, smooth_image(FISHEYE_SIZE))
    assert (await service.listing())["cameras"][0]["preview_source"] == "take"
    assert (await service.preview({"role": "ego", **HEAD_CHOICE}))["source"] == "take"


async def test_the_listing_carries_the_planners_warnings_for_a_choice_that_is_saved_and_switched_on(
    station, output
):
    # The solve saw the board only near the axis, and the saved correction looks much further out.
    record = good_record(camera=WRIST, max_field_angle_deg=12.0)
    install(station, WRIST_FILE, record)
    install(station, HEAD_FILE, head_record())
    service, host = tool(station, output, streams(head_stream()))

    def warnings(listing: dict) -> list[list[str]]:
        return [row["warnings"] for row in listing["cameras"]]

    assert warnings(await service.listing()) == [[], [], []]
    planned = plan_rectification(
        intrinsics_from_record(record, WRIST_FILE), (640, 480), OutputGeometry.from_record(SMALL_CHOICE)
    )
    # Whatever the planner's words for it: they are passed on, and the library's own tests pin them.
    assert planned.warnings
    # The reply to the save is the listing, so the warning is seen without a preview, and at every later read.
    saved = await service.save_plan(
        {"cameras": {"ego": {"enabled": True, **HEAD_CHOICE}, "wrist_left": {"enabled": True, **SMALL_CHOICE}}}
    )
    assert warnings(saved) == [[], list(planned.warnings), []]
    assert warnings(await service.listing()) == [[], list(planned.warnings), []]
    # A warning is not a problem: the camera keeps its controls.
    assert saved["cameras"][1]["problems"] == []
    # Switched off, the choice corrects nothing, so there is nothing to warn of.
    off = await service.save_plan({"cameras": {"wrist_left": {"enabled": False, **SMALL_CHOICE}}})
    assert warnings(off) == [[], [], []]
    # A saved choice that can no longer be planned has no plan to warn of; its problems say why.
    await service.save_plan({"cameras": {"wrist_left": {"enabled": True, **SMALL_CHOICE}}})
    install(station, WRIST_FILE, good_record(camera=WRIST, max_field_angle_deg=12.0, rms_calibrate_camera=0.82))
    listing = await service.listing()
    assert warnings(listing) == [[], [], []] and listing["cameras"][1]["problems"] != []
    (station / WRIST_FILE).unlink()
    assert warnings(await service.listing()) == [[], [], []]


async def test_a_preview_on_a_live_picture_shows_it_as_received_and_corrected_with_the_plans_figures(
    station, output
):
    install(station, WRIST_FILE, good_record(camera=WRIST))
    service, host = tool(station, output)
    picture = smooth_image()
    host.live[WRIST] = jpeg_of(picture)
    preview = await service.preview({"role": "wrist_left", **SMALL_CHOICE, "output_size_wh": [320, 240]})
    assert sorted(preview) == ["corrected_size_wh", "figures", "received_size_wh", "source", "tiles", "warnings"]
    assert (preview["source"], preview["received_size_wh"], preview["corrected_size_wh"]) == (
        "live",
        [640, 480],
        [320, 240],
    )
    received, corrected = image_of(preview["tiles"]["received"]), image_of(preview["tiles"]["corrected"])
    assert received.shape == (480, 640, 3) and corrected.shape == (240, 320, 3)
    # The received tile is the picture with the area kept outlined in green; the corrected one is another picture.
    green = (received[..., 1] > 200) & (received[..., 0] < 90) & (received[..., 2] < 90)
    assert green.sum() > 500 and np.abs(received.astype(int) - picture.astype(int)).mean() < 6
    # The planner's figures are passed on as it gives them; these are the ones the page reads.
    figures = preview["figures"]
    assert figures == json.loads(json.dumps(launcher_figures(good_record(camera=WRIST), (640, 480), (320, 240))))
    assert {"K", "field_of_view_deg", "outside_share", "principal_point", "source_pixels_per_output_pixel"} <= set(
        figures
    )
    assert figures["outside_share"] == 0.0 and len(figures["field_of_view_deg"]) == 2
    # Past the planner's ratio of source pixels to a pixel it warns, in its words, and does not refuse.
    planned = launcher_plan(
        good_record(camera=WRIST), (640, 480), {**SMALL_CHOICE, "output_size_wh": [320, 240]}, WRIST_FILE
    )
    assert figures["source_pixels_per_output_pixel"]["worst"] > ALIASING_RATIO
    assert planned.warnings and preview["warnings"] == list(planned.warnings)
    json.dumps(preview, allow_nan=False)


async def test_the_planners_warnings_reach_the_page_as_the_planner_words_them(station, output):
    # The solve saw the board only near the axis, and the corrected picture looks much further out.
    record = good_record(camera=WRIST, max_field_angle_deg=12.0)
    install(station, WRIST_FILE, record)
    service, host = tool(station, output)
    host.live[WRIST] = jpeg_of(smooth_image())
    preview = await service.preview({"role": "wrist_left", **SMALL_CHOICE})
    planned = launcher_plan(record, (640, 480), SMALL_CHOICE, WRIST_FILE)
    assert planned.warnings and preview["warnings"] == list(planned.warnings)
    assert preview["figures"]["field_angle_deg"]["calibrated"] == 12.0


async def test_a_preview_from_a_take_is_planned_for_the_picture_the_bridge_receives(station, output):
    install(station, HEAD_FILE, head_record())
    service, host = tool(station, output, streams(head_stream()))
    # The backend has no live picture of a camera that reaches the page over the bridge: the newest take that
    # holds its published picture stands in, enlarged to the picture the bridge receives.
    write_take(output / "session_a" / "episode_0", HEAD, smooth_image(FISHEYE_SIZE))
    preview = await service.preview({"role": "ego", **HEAD_CHOICE})
    assert (preview["source"], preview["received_size_wh"], preview["corrected_size_wh"]) == (
        "take",
        list(SOURCE),
        [960, 720],
    )
    # The figures are the launcher's plan's: of the received picture, not of the published one.
    launched = launcher_applied(head_record(), SOURCE, HEAD_CHOICE)
    assert preview["figures"]["K"] == launched["K"]
    assert preview["figures"]["source_pixels_per_output_pixel"] == launched["source_pixels_per_output_pixel"]
    # Under the planner's ratio of source pixels to a pixel nothing is said about shimmering detail.
    assert preview["figures"]["source_pixels_per_output_pixel"]["worst"] < ALIASING_RATIO
    assert preview["warnings"] == list(launcher_plan(head_record(), SOURCE, HEAD_CHOICE).warnings)
    # The received picture is the take's frame enlarged to the size the bridge receives.
    received, corrected = image_of(preview["tiles"]["received"]), image_of(preview["tiles"]["corrected"])
    assert received.shape == (992, 1280, 3) and corrected.shape == (720, 960, 3)


async def test_pictures_larger_than_a_dialog_shows_are_shrunk_for_sending_and_keep_their_stated_size(
    station, output, monkeypatch
):
    install(station, HEAD_FILE, head_record())
    service, host = tool(station, output)
    write_take(output / "session_a" / "episode_0", HEAD, smooth_image(FISHEYE_SIZE))
    monkeypatch.setattr(rectification_service, "_MAX_TILE_SIDE", 320)
    preview = await service.preview({"role": "ego", **HEAD_CHOICE})
    assert (preview["received_size_wh"], preview["corrected_size_wh"]) == (list(SOURCE), [960, 720])
    assert image_of(preview["tiles"]["received"]).shape == (248, 320, 3)
    assert image_of(preview["tiles"]["corrected"]).shape == (240, 320, 3)


async def test_a_preview_is_refused_with_what_is_missing_or_wrong(station, output, caplog):
    service, host = tool(station, output)
    ask = {"role": "wrist_left", **SMALL_CHOICE}
    await refused(
        service.preview({**ask, "role": "chest"}), 400, "role must be one of ego, wrist_left, wrist_right"
    )
    await refused(service.preview({**ask, "role": ["ego"]}), 400)
    await refused(
        service.preview({**ask, "role": "wrist_right"}),
        409,
        "no camera is assigned to the right wrist camera role",
    )
    await refused(service.preview(ask), 409, "the left wrist camera is not calibrated yet")
    install(station, WRIST_FILE, {"K": "nonsense"})
    await refused(
        service.preview(ask),
        409,
        "the left wrist camera's calibration cannot be used: left_wrist_camera_intrinsics.json: K is not numeric",
    )
    install(station, WRIST_FILE, good_record(camera="cam_a"))
    said = (await refused(service.preview(ask), 409)).detail
    assert said.startswith("left_wrist_camera_intrinsics.json was solved for camera 'cam_a'")
    install(station, WRIST_FILE, good_record(camera=WRIST))
    await refused(service.preview(ask), 409, NO_PICTURE)
    host.live[WRIST] = b"not a jpeg"
    await refused(service.preview(ask), 409, "the live picture could not be decoded")
    # A picture of another size than the calibration's is another picture: how the two relate would be a guess.
    host.live[WRIST] = jpeg_of(smooth_image((320, 240)))
    await refused(
        service.preview(ask), 409, "the live picture is 320x240, and the calibration was solved at 640x480"
    )
    del host.live[WRIST]
    # A take of another size is not the camera's picture as its calibration saw it: it is passed over, here
    # and in the listing alike.
    write_take(output / "session_a" / "episode_0", WRIST, smooth_image((320, 240)))
    await refused(service.preview(ask), 409, NO_PICTURE)
    assert (await service.listing())["cameras"][1]["preview_source"] is None
    # The planner's refusals come as it words them, alone.
    host.live[WRIST] = jpeg_of(smooth_image())
    wrist, wide = good_record(camera=WRIST), {**SMALL_CHOICE, "balance": 1.0}
    no_source = planners_refusal(wrist, (640, 480), wide, WRIST_FILE)
    # This one names the share of the picture left empty, as the planner words a share.
    assert no_source.startswith(share_left_empty(wrist, (640, 480), wide, WRIST_FILE))
    await refused(service.preview({**ask, "balance": 1.0}), 409, no_source)
    # A solve error that is too large, and one no float can hold, which is no solve error to the planner.
    for error in (0.82, 10**400):
        unusable = good_record(camera=WRIST, rms_calibrate_camera=error)
        install(station, WRIST_FILE, unusable)
        await refused(service.preview(ask), 409, planners_refusal(unusable, (640, 480), SMALL_CHOICE, WRIST_FILE))


@pytest.mark.parametrize(
    "change",
    [
        {"output_size_wh": [641, 480]},
        {"output_size_wh": "large"},
        {"output_size_wh": None},
        {"balance": 1.5},
        {"fov_scale": 0},
        {"allow_border": "false"},
        # A whole number no float can hold is no balance and no matrix to the planner, which refuses it itself.
        {"balance": 10**400},
        {"fov_scale": 10**400},
        {"output_size_wh": [10**400, 480]},
        {"K": [[10**400, 0, 0], [0, 1, 0], [0, 0, 1]]},
    ],
)
async def test_a_geometry_the_planner_would_not_take_is_refused_in_its_words_before_anything_is_read(
    station, output, change
):
    service, host = tool(station, output)
    said = geometry_refusal({**HEAD_CHOICE, **change})
    await refused(service.preview({"role": "ego", **HEAD_CHOICE, **change}), 409, said)
    assert host.refreshed == 0


async def test_a_take_that_cannot_be_read_refuses_the_preview_in_words_and_logs_why(
    station, output, caplog, monkeypatch
):
    install(station, HEAD_FILE, head_record())
    service, host = tool(station, output)
    write_take(output / "session_a" / "episode_0", HEAD, smooth_image(FISHEYE_SIZE))

    def torn(take, camera):
        raise ValueError(f"no frame count in {output}")

    # The video opened for its size a moment ago, and its frames cannot be had.
    monkeypatch.setattr(rectification_service.CalibrationTake, "frame_count", torn)
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        said = (await refused(service.preview({"role": "ego", **HEAD_CHOICE}), 409)).detail
    assert said == "the newest take of this camera could not be read" and str(output) not in said
    assert "could not be read for a rectification preview" in caplog.text


async def test_a_take_whose_video_cannot_be_opened_is_not_a_picture_of_the_cameras_size(station, output):
    install(station, HEAD_FILE, head_record())
    service, host = tool(station, output)
    episode = write_take(output / "session_a" / "episode_0", HEAD, smooth_image(FISHEYE_SIZE))
    (episode / f"{HEAD}.mp4").write_bytes(b"not a video")
    await refused(service.preview({"role": "ego", **HEAD_CHOICE}), 409, NO_PICTURE)
    assert (await service.listing())["cameras"][0]["preview_source"] is None
    assert NO_PICTURE == (
        "there is no live picture of this camera as it is received, and no recorded take holds its picture "
        "uncorrected at the size its calibration was solved at; record a take with the capture stack started "
        "without rectification"
    )


async def test_saving_plans_each_choice_writes_the_file_and_answers_with_the_listing(station, output):
    install(station, HEAD_FILE, head_record())
    install(station, WRIST_FILE, good_record(camera=WRIST))
    service, host = tool(station, output, streams(head_stream()))
    body = {"cameras": {"ego": {"enabled": True, **HEAD_CHOICE}, "wrist_left": None, "wrist_right": None}}
    listing = await service.save_plan(body)
    assert json.loads((station / "rectification" / "plan.json").read_text()) == {
        "version": 1,
        "cameras": {"ego": {"enabled": True, **HEAD_CHOICE}},
    }
    # Nothing is applied until the capture stack is started again, and the reply says so.
    assert listing["restart_needed"] is True
    assert listing["cameras"][0]["plan"] == {"enabled": True, **HEAD_CHOICE}
    assert listing["cameras"][0]["applied"] is None and listing["cameras"][1]["plan"] is None
    # A role the request does not name keeps what is saved for it; one sent as null loses its entry.
    await service.save_plan({"cameras": {"wrist_left": {"enabled": True, **SMALL_CHOICE}}})
    assert sorted(read_plans(station)) == ["ego", "wrist_left"]
    listing = await service.save_plan({"cameras": {"ego": None}})
    assert sorted(read_plans(station)) == ["wrist_left"] and listing["cameras"][0]["plan"] is None
    # Switched off, a choice is kept for the day it is switched on, and nothing is planned for it.
    (station / WRIST_FILE).unlink()
    listing = await service.save_plan({"cameras": {"wrist_left": {"enabled": False, **SMALL_CHOICE}}})
    assert read_plans(station) == {"wrist_left": {"enabled": False, **SMALL_CHOICE}}
    assert listing["restart_needed"] is False


async def test_a_plan_file_that_cannot_be_understood_is_listed_as_nothing_saved_and_replaced_by_the_next_save(
    station, output
):
    install(station, HEAD_FILE, head_record())
    install(station / "rectification", "plan.json", '{"version": 1, "cameras": {"wrist_left": 7}}')
    service, host = tool(station, output, streams(head_stream()))
    listing = await service.listing()
    assert [row["plan"] for row in listing["cameras"]] == [None, None, None]
    # Not a reason against the calibration: the page takes a camera's controls away while its problems are
    # not empty, and the save that repairs the file is made with them.
    assert listing["cameras"][0]["problems"] == [] and listing["restart_needed"] is False
    # Said of the station as a whole, in the library's sentence, with the way out the launcher's refusal names.
    assert listing["plan_file_usable"] is False
    assert listing["notes"] == [
        "The saved rectification choices are not used: plan.json does not say whether its entry for wrist_left "
        "is enabled. Saving from this tool replaces the file with what its controls show."
    ]
    assert str(station) not in listing["notes"][0]
    saved = await service.save_plan({"cameras": {"ego": {"enabled": True, **HEAD_CHOICE}}})
    assert saved["cameras"][0]["plan"] == {"enabled": True, **HEAD_CHOICE} and saved["restart_needed"] is True
    assert (saved["plan_file_usable"], saved["notes"]) == (True, [])
    assert json.loads(plan_path(station).read_text()) == {
        "version": 1,
        "cameras": {"ego": {"enabled": True, **HEAD_CHOICE}},
    }


@pytest.mark.parametrize(
    "content", ["{not json", '{"version": 2, "cameras": {}}', '{"version": 1, "cameras": []}']
)
async def test_a_save_that_changes_nothing_replaces_a_plan_file_that_cannot_be_understood(
    station, output, content
):
    # On a station with no usable lens calibration the page has no control to change, and still has to repair it.
    install(station / "rectification", "plan.json", content)
    service, host = tool(station, output)
    listing = await service.listing()
    said = rectification_files.PlanFileError
    with pytest.raises(said) as unusable:
        rectification_files.read_plan(station)
    assert listing["plan_file_usable"] is False
    assert listing["notes"] == [PLAN_FILE_NOTE.format(problem=unusable.value), STREAMS_UNKNOWN_NOTE]
    saved = await service.save_plan({"cameras": {"ego": None, "wrist_left": None, "wrist_right": None}})
    assert (saved["plan_file_usable"], saved["notes"]) == (True, [STREAMS_UNKNOWN_NOTE])
    assert json.loads(plan_path(station).read_text()) == {"version": 1, "cameras": {}}


async def test_a_choice_that_cannot_be_planned_refuses_the_save_naming_its_role_and_nothing_is_written(
    station, output
):
    install(station, HEAD_FILE, head_record())
    service, host = tool(station, output, streams(head_stream()))
    await service.save_plan({"cameras": {"ego": {"enabled": True, **HEAD_CHOICE}}})
    before = (station / "rectification" / "plan.json").read_bytes()

    async def refused_save(cameras: dict, detail: str, role: str, status: int = 409) -> None:
        refusal = await refused(service.save_plan({"cameras": cameras}), status, detail)
        # The planner's sentence alone as the detail, the role beside it, and the file as it was.
        assert refusal.extra == {"role": role}
        assert (station / "rectification" / "plan.json").read_bytes() == before

    wide = {"enabled": True, **HEAD_CHOICE, "balance": 1.0}
    no_source = planners_refusal(head_record(), SOURCE, wide)
    assert no_source.startswith(share_left_empty(head_record(), SOURCE, wide))
    await refused_save({"ego": wide}, no_source, "ego")
    # The first role refused is named, and a sound choice sent beside it is not saved either.
    await refused_save(
        {
            "ego": {"enabled": True, **HEAD_CHOICE, "fov_scale": 0.9},
            "wrist_left": {"enabled": True, **SMALL_CHOICE},
        },
        "the left wrist camera is not calibrated yet",
        "wrist_left",
    )
    await refused_save({"ego": {**HEAD_CHOICE}}, ENABLED_NOT_STATED, "ego")
    # A geometry the planner would not take is refused in its words, switched on or off, and so is a whole
    # number no float can hold.
    for malformed in (
        "on",
        {"enabled": False, **HEAD_CHOICE, "output_size_wh": [961, 720]},
        {"enabled": True, **HEAD_CHOICE, "balance": 10**400},
    ):
        await refused_save({"ego": malformed}, geometry_refusal(malformed), "ego")
    install(station, WRIST_FILE, good_record(camera="cam_a"))
    await refused_save(
        {"wrist_left": {"enabled": True, **SMALL_CHOICE}},
        "left_wrist_camera_intrinsics.json was solved for camera 'cam_a', and 'left_wrist_camera' fills the role "
        "now; calibrate this camera to replace it",
        "wrist_left",
    )
    install(station, WRIST_FILE, {"K": "nonsense"})
    await refused_save(
        {"wrist_left": {"enabled": True, **SMALL_CHOICE}},
        "the left wrist camera's calibration cannot be used: left_wrist_camera_intrinsics.json: K is not numeric",
        "wrist_left",
    )
    # A picture size no float can hold, in a calibration written by hand, is beyond the planner's gates: the
    # backend's own sentence stands in for theirs.
    install(station, HEAD_FILE, head_record(image_size_wh=[10**400, 496]))
    await refused_save(
        {"ego": {"enabled": True, **HEAD_CHOICE}}, f"the calibration cannot be used: {TOO_LARGE}", "ego"
    )


async def test_a_choice_is_planned_for_the_picture_the_bridge_receives_in_this_run(station, output):
    install(station, HEAD_FILE, head_record())
    other = CameraStream(HEAD, "head", "ego", (1920, 1080), 2, (960, 540), None)
    service, host = tool(station, output, streams(other))
    choice = {"enabled": True, **HEAD_CHOICE}
    refusal = await refused(service.save_plan({"cameras": {"ego": choice}}), 409)
    # The launcher would refuse to start on it, in the same words.
    assert refusal.detail == planners_refusal(head_record(), (1920, 1080), choice)
    assert refusal.extra == {"role": "ego"} and read_plans(station) == {}


@pytest.mark.parametrize(
    ("body", "detail"),
    [
        ({}, "cameras must be an object of camera role to its choice or null"),
        ({"cameras": [{"ego": None}]}, "cameras must be an object of camera role to its choice or null"),
        ({"cameras": {"chest": None}}, "role must be one of ego, wrist_left, wrist_right"),
    ],
)
async def test_a_save_that_names_no_roles_or_an_unknown_one_is_a_400(station, output, body, detail):
    service, host = tool(station, output)
    refusal = await refused(service.save_plan(body), 400, detail)
    assert refusal.extra == {} and host.refreshed == 0 and not (station / "rectification").exists()


async def test_a_plan_file_that_cannot_be_written_is_a_503_that_names_no_path(
    station, output, monkeypatch, caplog
):
    service, host = tool(station, output)

    def full_disk(directory, cameras):
        raise OSError(28, "No space left on device", str(plan_path(directory)))

    # The library's writer as the service calls it: how it writes the file is the library's own.
    monkeypatch.setattr(rectification_service, "write_plan", full_disk)
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        refusal = await refused(service.save_plan({"cameras": {"ego": None}}), 503, PLAN_NOT_WRITTEN)
    assert refusal.extra == {} and "No space left on device" in caplog.text
    assert str(station) not in refusal.detail and not plan_path(station).exists()
