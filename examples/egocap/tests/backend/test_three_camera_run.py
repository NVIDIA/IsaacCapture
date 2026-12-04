# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A run the launcher started for three cameras, as the backend takes it. The run is made with the launcher's
own planning and its own writer of the streams state, and read with the backend's reader: the files every
session of the run carries, what the recorder is told to copy, and what the Rectification tool and the
calibration tools say of each camera."""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from egocap.calibration.files import ROLE_INTRINSICS, ROLE_LENS_INTRINSICS, intrinsics_from_record, load_intrinsics
from egocap.calibration.rectification_files import STREAMS_STATE_ENV, write_plan, write_streams_state
from egocap.calibration.rectify import OutputGeometry, plan_rectification
from egocap_web import app as app_module
from egocap_web.auto_align import AutoAligner
from egocap_web.calibration_common import ROLE_PHRASES
from egocap_web.rectification_service import (
    RECTIFIED_NOW,
    ROLE_DISAGREES_NOTE,
    ROLE_FOLLOWS_STATION_NOTE,
    standing,
)
from egocap_web.station_config import load_station_config
from egocap_web.streams_state import (
    LENS_CHANGED,
    SESSION_RECORD_NAME,
    SessionFiles,
    streams_state_from_env,
    streams_unknown,
)
from tests.backend.test_calibration_service import CAMERA_TAKE, World, refused
from tests.recording.unit.calibration_rectify_helpers import camera_matrix, fisheye_record, good_record

EGOCAP = Path(__file__).resolve().parents[2]
# tools/ is a plain scripts directory, not a package.
sys.path.insert(0, str(EGOCAP / "tools"))
import start_system as launcher  # noqa: E402

#: Each bridged camera: the name its stream and its video go by, the size it sends, and its role.
CAMERAS = (
    ("head", (640, 496), "ego"),
    ("left_wrist", (640, 480), "wrist_left"),
    ("right_wrist", (640, 496), "wrist_right"),
)
NAMES = [name for name, _size, _role in CAMERAS]
ROLE_OF = {name: role for name, _size, role in CAMERAS}
#: The station's roles as an operator sets them to the cameras the launcher bridges.
ASSIGNED = [(role, name) for name, _size, role in CAMERAS]
PLAN = {
    "ego": {"enabled": True, "output_size_wh": [480, 360], "balance": 0.0, "fov_scale": 1.0},
    "wrist_left": {"enabled": True, "output_size_wh": [320, 240], "balance": 0.0, "fov_scale": 1.0},
    "wrist_right": {"enabled": True, "output_size_wh": [400, 300], "balance": 0.1, "fov_scale": 1.0},
}
PLAN = {role: {**entry, "allow_border": role == "wrist_right", "K": None} for role, entry in PLAN.items()}
LOGGER = "isaaccapture.egocap.streams_state"


def lenses() -> dict[str, dict]:
    """A lens of its own for each role, stamped for the camera that fills it."""
    return {
        "ego": fisheye_record(camera="head"),
        "wrist_left": good_record(camera="left_wrist"),
        "wrist_right": fisheye_record(camera="right_wrist", K=camera_matrix(300.0, 330.0, 250.0).tolist()),
    }


def launch(tmp_path: Path, plan=PLAN, no_rectify: bool = False) -> SimpleNamespace:
    """Start a three-camera run as the launcher does up to the point it starts anything: plan each stream from
    its role's lens, write the streams state, and hand the backend the file's name."""
    calibration, run = tmp_path / "calibration", tmp_path / "run"
    calibration.mkdir(parents=True, exist_ok=True)
    run.mkdir(exist_ok=True)
    for role, record in lenses().items():
        (calibration / ROLE_INTRINSICS[role]).write_text(json.dumps(record, indent=2))
    write_plan(calibration, plan)
    streams = [
        launcher.BridgedStream(name, launcher.stream_track(name), size, role) for name, size, role in CAMERAS
    ]
    planned = {} if no_rectify else launcher.plan_rectifications(streams, calibration, run)
    path = run / launcher.STREAMS_STATE_FILE
    write_streams_state(path, launcher.published_cameras(streams, planned), no_rectify=no_rectify)
    state = streams_state_from_env({STREAMS_STATE_ENV: str(path)})
    return SimpleNamespace(state=state, calibration=calibration, run=run)


def planned(calibration: Path, name: str):
    size = next(size for camera, size, _role in CAMERAS if camera == name)
    role = ROLE_OF[name]
    return plan_rectification(
        load_intrinsics(calibration / ROLE_INTRINSICS[role]), size, OutputGeometry.from_record(PLAN[role])
    )


def test_the_backend_reads_the_launchers_three_camera_report_as_three_corrected_cameras_each_in_its_role(
    tmp_path, caplog
):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        run = launch(tmp_path)
    assert not streams_unknown(run.state) and sorted(run.state.cameras) == NAMES
    assert "Streams state: 3 camera stream(s), corrected: head, left_wrist, right_wrist" in caplog.text
    for name, size, role in CAMERAS:
        stream = run.state.camera(name)
        assert (stream.stream, stream.role, stream.source_size_wh, stream.divisor) == (name, role, size, 1)
        assert stream.published_size_wh == tuple(PLAN[role]["output_size_wh"])
        assert run.state.rectified(name) and run.state.stamp(name) is None
        corrected = run.state.corrected_camera(name)
        # Each camera's corrected matrix is its own plan's: no camera is described by another's correction.
        assert corrected.K.tolist() == planned(run.calibration, name).K.tolist()
        assert corrected.image_size_wh == tuple(PLAN[role]["output_size_wh"]) and not corrected.dist.any()


def test_every_session_of_the_run_carries_one_record_and_for_each_role_the_corrected_camera_and_its_own_lens(
    tmp_path,
):
    run = launch(tmp_path)
    files = SessionFiles(run.state, lambda: run.calibration)
    names = [file.name for file in files.files]
    assert names[0] == SESSION_RECORD_NAME and len(names) == 7 and len(set(names)) == 7
    assert sorted(names[1:]) == sorted([*ROLE_INTRINSICS.values(), *ROLE_LENS_INTRINSICS.values()])
    assert files.ensure() is None and files.problem is None
    by_name = {file.name: file.source for file in files.files}
    assert all(source.parent == run.run and source.is_file() for source in by_name.values())
    record = json.loads(by_name[SESSION_RECORD_NAME].read_text())
    assert record == run.state.session_record() and sorted(record["cameras"]) == NAMES
    for name, _size, role in CAMERAS:
        # Under the role's usual name, the camera the recorded video is a picture of.
        described = json.loads(by_name[ROLE_INTRINSICS[role]].read_text())
        assert "table" not in described and "table" in record["cameras"][name]
        corrected = intrinsics_from_record(described, ROLE_INTRINSICS[role])
        assert corrected.image_size_wh == tuple(PLAN[role]["output_size_wh"]) and not corrected.dist.any()
        assert corrected.K.tolist() == planned(run.calibration, name).K.tolist()
        assert described["calibration"]["file"] == ROLE_INTRINSICS[role]
        # Under its lens name, that role's own lens, byte for byte: the one its correction was built from.
        lens = (run.calibration / ROLE_INTRINSICS[role]).read_bytes()
        assert by_name[ROLE_LENS_INTRINSICS[role]].read_bytes() == lens
        assert described["calibration"]["sha256"] == hashlib.sha256(lens).hexdigest()
    carried = {by_name[name].read_bytes() for name in ROLE_LENS_INTRINSICS.values()}
    assert len(carried) == 3


@pytest.mark.parametrize("role", ["wrist_left", "wrist_right"])
def test_a_wrist_lens_replaced_during_the_run_holds_the_take_and_names_that_wrists_file(tmp_path, role):
    run = launch(tmp_path)
    (run.calibration / ROLE_INTRINSICS[role]).write_text(json.dumps(fisheye_record(camera="another")))
    files = SessionFiles(run.state, lambda: run.calibration)
    assert files.ensure() == LENS_CHANGED.format(name=ROLE_INTRINSICS[role])
    # Still named, so the recorder requires it and opens no session without it.
    assert ROLE_LENS_INTRINSICS[role] in [file.name for file in files.files]
    assert not (run.run / f"session_{ROLE_LENS_INTRINSICS[role]}").exists()


def test_the_recorder_is_told_to_copy_all_three_roles_files_into_every_session_and_to_require_them(
    tmp_path, monkeypatch
):
    run = launch(tmp_path)
    monkeypatch.setattr(app_module, "calibration_dir", lambda: run.calibration)
    files = SessionFiles(run.state, lambda: run.calibration)
    # The copies are written before a session opens, by the coordinator; the assets only name them.
    assert files.ensure() is None
    assets = app_module._session_calibration_assets(files)
    names = [asset.name for asset in assets]
    # The station's files keep their names and order; the run's record and the three lenses follow them.
    assert names[: len(app_module._STATION_CALIBRATION_FILES)] == list(app_module._STATION_CALIBRATION_FILES)
    assert names[len(app_module._STATION_CALIBRATION_FILES)] == SESSION_RECORD_NAME
    assert sorted(names[len(app_module._STATION_CALIBRATION_FILES) + 1 :]) == sorted(ROLE_LENS_INTRINSICS.values())
    by_name = {asset.name: asset for asset in assets}
    for role in ROLE_INTRINSICS:
        # Each role's own file is now the run's: the corrected camera, not the station's lens.
        corrected = by_name[ROLE_INTRINSICS[role]]
        assert corrected.required and corrected.path == run.run / f"session_{ROLE_INTRINSICS[role]}"
        assert by_name[ROLE_LENS_INTRINSICS[role]].required and by_name[ROLE_LENS_INTRINSICS[role]].path.is_file()
    assert by_name[SESSION_RECORD_NAME].required
    others = set(names) - {SESSION_RECORD_NAME, *ROLE_INTRINSICS.values(), *ROLE_LENS_INTRINSICS.values()}
    assert others and all(not by_name[name].required for name in others)


def test_one_corrected_camera_beside_two_published_as_received_gives_the_sessions_that_cameras_files_only(
    tmp_path, monkeypatch
):
    only_the_right_wrist = {**PLAN, "ego": {**PLAN["ego"], "enabled": False}, "wrist_left": None}
    run = launch(tmp_path, {role: entry for role, entry in only_the_right_wrist.items() if entry is not None})
    assert [run.state.rectified(name) for name in NAMES] == [False, False, True]
    # A camera published as received says by how much the bridge shrank it, for a lens solved from its picture.
    assert run.state.stamp("head") == {"divisor": 2, "source_size_wh": [640, 496]}
    assert run.state.stamp("left_wrist") == {"divisor": 2, "source_size_wh": [640, 480]}
    files = SessionFiles(run.state, lambda: run.calibration)
    assert [file.name for file in files.files] == [
        SESSION_RECORD_NAME,
        ROLE_INTRINSICS["wrist_right"],
        ROLE_LENS_INTRINSICS["wrist_right"],
    ]
    assert files.ensure() is None
    assert sorted(run.state.session_record()["cameras"]) == ["right_wrist"]
    monkeypatch.setattr(app_module, "calibration_dir", lambda: run.calibration)
    by_name = {asset.name: asset for asset in app_module._session_calibration_assets(files)}
    # The other two roles' files stay the station's lens calibrations, which describe their recorded video.
    for role in ("ego", "wrist_left"):
        assert by_name[ROLE_INTRINSICS[role]].path == run.calibration / ROLE_INTRINSICS[role]
        assert not by_name[ROLE_INTRINSICS[role]].required and ROLE_LENS_INTRINSICS[role] not in by_name


def test_a_run_started_without_rectification_reports_three_cameras_and_gives_its_sessions_no_file(tmp_path):
    run = launch(tmp_path, no_rectify=True)
    assert run.state.no_rectify and sorted(run.state.cameras) == NAMES
    assert not any(run.state.rectified(name) for name in NAMES)
    assert SessionFiles(run.state, lambda: run.calibration).files == ()
    assert run.state.session_record() is None


# --- what the Rectification tool says of each camera -----------------------------------------------------------


def test_the_rectification_tool_lists_each_role_with_its_own_camera_stream_and_applied_correction(tmp_path):
    run = launch(tmp_path)
    listing = standing(run.calibration, ASSIGNED, run.state)
    assert [row["role"] for row in listing["cameras"]] == list(ROLE_INTRINSICS)
    assert listing["notes"] == [] and listing["streams_reported"] and not listing["restart_needed"]
    for row, (name, size, role) in zip(listing["cameras"], CAMERAS, strict=True):
        assert (row["camera"], row["intrinsics_file"], row["installed"]) == (name, ROLE_INTRINSICS[role], True)
        assert row["problems"] == [] and row["plan_problem"] is None and row["restart_needed"] is False
        assert row["stream"] == {
            "source_size_wh": list(size),
            "divisor": 1,
            "published_size_wh": PLAN[role]["output_size_wh"],
        }
        applied = row["applied"]
        assert applied["plan_matches"] and applied["calibration_matches"]
        assert applied["output_size_wh"] == PLAN[role]["output_size_wh"]
        assert applied["balance"] == PLAN[role]["balance"]
    assert [row["model"] for row in listing["cameras"]] == ["fisheye", "pinhole", "fisheye"]


def test_the_tool_says_which_camera_is_corrected_and_which_is_published_as_received(tmp_path):
    run = launch(tmp_path, {**PLAN, "wrist_left": {**PLAN["wrist_left"], "enabled": False}})
    rows = {row["role"]: row for row in standing(run.calibration, ASSIGNED, run.state)["cameras"]}
    assert rows["ego"]["applied"] is not None and rows["wrist_right"]["applied"] is not None
    # Bridged and not corrected: its stream is known, and nothing is applied to it.
    assert rows["wrist_left"]["applied"] is None
    assert rows["wrist_left"]["stream"] == {
        "source_size_wh": [640, 480],
        "divisor": 2,
        "published_size_wh": [320, 240],
    }


def test_a_choice_saved_for_one_camera_after_the_start_waits_for_a_restart_on_that_camera_alone(tmp_path):
    run = launch(tmp_path)
    write_plan(run.calibration, {**PLAN, "wrist_left": {**PLAN["wrist_left"], "output_size_wh": [400, 300]}})
    listing = standing(run.calibration, ASSIGNED, run.state)
    assert [row["restart_needed"] for row in listing["cameras"]] == [False, True, False]
    assert listing["restart_needed"] is True


def test_the_tool_shows_the_launchers_camera_for_each_role_and_says_where_the_stations_roles_differ(tmp_path):
    run = launch(tmp_path)
    # A station whose roles were never given to the bridged cameras.
    unassigned = [(role, None) for role in ROLE_INTRINSICS]
    listing = standing(run.calibration, unassigned, run.state)
    assert [row["camera"] for row in listing["cameras"]] == NAMES
    assert listing["notes"] == [
        ROLE_DISAGREES_NOTE.format(bridged=repr(name), phrase=ROLE_PHRASES[role], assigned="no camera")
        for name, _size, role in CAMERAS
    ]
    # A station whose wrists are given to each other's cameras, both bridged: each role shows the camera the
    # station gives it, as the next start will take it, and what the launcher started it as is said.
    crossed = [("ego", "head"), ("wrist_left", "right_wrist"), ("wrist_right", "left_wrist")]
    listing = standing(run.calibration, crossed, run.state)
    assert [row["camera"] for row in listing["cameras"]] == ["head", "right_wrist", "left_wrist"]
    assert [row["started_as"] for row in listing["cameras"]] == ["ego", "wrist_right", "wrist_left"]
    assert listing["notes"] == [
        ROLE_FOLLOWS_STATION_NOTE.format(
            bridged="'left_wrist'", phrase="left wrist camera", assigned="camera 'right_wrist'"
        ),
        ROLE_FOLLOWS_STATION_NOTE.format(
            bridged="'right_wrist'", phrase="right wrist camera", assigned="camera 'left_wrist'"
        ),
    ]


# --- what the calibration tools say of each camera -------------------------------------------------------------


@pytest.fixture
async def world(tmp_path):
    """A station whose three roles are given to the three cameras a run bridges and corrects."""
    run = launch(tmp_path / "launched")
    made = World(tmp_path, streams=run.state)
    made.roles.update({role: name for role, name in ASSIGNED})
    made.calibration = run.calibration
    made.offered = frozenset(NAMES)
    made.over_livekit.update(NAMES)
    made.sizes = {name: tuple(PLAN[role]["output_size_wh"]) for name, _size, role in CAMERAS}
    yield made
    await made.service.aclose()


async def test_the_calibration_tools_know_each_of_the_three_cameras_as_corrected_and_refuse_its_lens_take(world):
    overview = await world.service.overview(None)
    assert [(camera["role"], camera["camera"]) for camera in overview["cameras"]] == ASSIGNED
    assert [camera["rectified"] for camera in overview["cameras"]] == [True, True, True]
    assert [camera["video_room"] for camera in overview["cameras"]] == [True, True, True]
    assert [camera["rectification_waits"] for camera in overview["cameras"]] == [False, False, False]
    # A corrected picture has the size its correction gave it: nothing is said of the lens file's size.
    assert all(camera["picture_notes"] == {"lens": None, "position": None} for camera in overview["cameras"])
    assert overview["rectification"] == {"restart_needed": False, "streams_reported": True, "notes": []}
    for role in ROLE_INTRINSICS:
        take = {**CAMERA_TAKE, "role": role, "mode": "intrinsic"}
        await refused(world.service.start_recording(take), 409, RECTIFIED_NOW)


async def test_a_camera_published_as_received_beside_corrected_ones_is_the_only_one_whose_lens_is_calibrated(
    tmp_path,
):
    run = launch(tmp_path / "launched", {**PLAN, "wrist_left": {**PLAN["wrist_left"], "enabled": False}})
    world = World(tmp_path, streams=run.state)
    world.roles.update({role: name for role, name in ASSIGNED})
    world.calibration = run.calibration
    world.offered = frozenset(NAMES)
    try:
        overview = await world.service.overview(None)
        assert [camera["rectified"] for camera in overview["cameras"]] == [True, False, True]
        await refused(
            world.service.start_recording({**CAMERA_TAKE, "role": "wrist_right", "mode": "intrinsic"}),
            409,
            RECTIFIED_NOW,
        )
        started = await world.service.start_recording({**CAMERA_TAKE, "role": "wrist_left", "mode": "intrinsic"})
        assert started["phase"] == "recording"
        await world.service.cancel_recording()
    finally:
        await world.service.aclose()


async def test_a_station_that_gives_its_roles_to_no_bridged_camera_is_told_so_by_the_calibration_tools(tmp_path):
    run = launch(tmp_path / "launched")
    world = World(tmp_path, streams=run.state)
    world.roles.update({role: None for role in ROLE_INTRINSICS})
    world.calibration = run.calibration
    try:
        overview = await world.service.overview(None)
        # The tools go by the station's roles; what the launcher bridges under each is said beside them.
        assert [camera["camera"] for camera in overview["cameras"]] == [None, None, None]
        assert overview["rectification"]["notes"] == [
            ROLE_DISAGREES_NOTE.format(bridged=repr(name), phrase=ROLE_PHRASES[role], assigned="no camera")
            for name, _size, role in CAMERAS
        ]
    finally:
        await world.service.aclose()


# --- time alignment --------------------------------------------------------------------------------------------


def test_takes_of_three_bridged_cameras_are_aligned_when_the_index_source_is_the_head_streams_name(
    tmp_path, caplog
):
    recorded = frozenset(NAMES)
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap_web.auto_align"):
        aligner = AutoAligner(tmp_path, "head")
        aligner.note_video_sources(recorded, recorded)
        assert aligner._session_alignable and caplog.text == ""
        # The station file's index source must be the head stream's own name: another camera's name, as the
        # shipped example station has, switches alignment off for the session and says so in the log.
        misnamed = AutoAligner(tmp_path, "head_human_camera")
        misnamed.note_video_sources(recorded, recorded)
        assert not misnamed._session_alignable
        assert "automatic time alignment is off: index source 'head_human_camera'" in caplog.text
        # One of the three without a sensor capture time leaves every take of the session unaligned.
        aligner.note_video_sources(recorded, frozenset({"head", "left_wrist"}))
        assert not aligner._session_alignable


# --- the station file ------------------------------------------------------------------------------------------


def test_the_example_station_for_bridged_cameras_loads_with_no_capture_server_camera_and_the_head_as_index():
    resolved = load_station_config(
        EGOCAP / "recording" / "egocap" / "stations" / "ego_stations.bridged.example.yaml"
    )
    assert resolved.cameras == () and resolved.alignment_index == "head"
    assert resolved.data_check is None and resolved.operator_name in (None, "")
    # The index source is a camera the launcher's three-camera example bridges, by its stream id.
    assert resolved.alignment_index in NAMES
