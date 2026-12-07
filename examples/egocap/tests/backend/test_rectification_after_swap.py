# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Between a change of the camera roles and the next start, the Rectification tool judges each role's lens file
and saved choice for the camera the roles in effect give the role, with that camera's own stream: nothing is
refused there that the next start accepts."""

from __future__ import annotations

from pathlib import Path

from egocap.calibration.files import ROLE_INTRINSICS, load_intrinsics
from egocap.calibration.rectification_files import CameraStream, StreamsState
from egocap.calibration.rectify import OutputGeometry, plan_rectification
from egocap_web import calibration_moves as cm
from egocap_web import rectification_service as rs
from egocap_web.rectification_service import RectificationService, bridged_stream, role_camera, standing
from tests.backend.test_calibration_service import World
from tests.backend.test_rectification_service import Host
from tests.backend.test_three_camera_run import CAMERAS, PLAN, launch, launcher

STARTED = {"ego": "head", "wrist_left": "left_wrist", "wrist_right": "right_wrist"}
SWAPPED = {"ego": "head", "wrist_left": "right_wrist", "wrist_right": "left_wrist"}
SIZES = {name: size for name, size, _role in CAMERAS}
#: One view that both wrists' lenses can be corrected to, saved for each wrist role.
WRIST_VIEW = {
    "enabled": True,
    "output_size_wh": [320, 240],
    "balance": 0.1,
    "fov_scale": 1.0,
    "allow_border": True,
    "K": None,
}
SAVED = {"ego": PLAN["ego"], "wrist_left": WRIST_VIEW, "wrist_right": WRIST_VIEW}


def _swapped_on_the_page(tmp_path: Path):
    """A run started with each wrist camera in its own role, corrected; then the wrists are exchanged on the
    page, and the engine moves each stamped lens file to the role its camera now fills."""
    run = launch(tmp_path, plan=SAVED)
    plan = cm.plan_moves(run.calibration, STARTED, SWAPPED)
    assert [(step.source, step.destination) for step in plan.steps] == [
        (ROLE_INTRINSICS["wrist_left"], ROLE_INTRINSICS["wrist_right"]),
        (ROLE_INTRINSICS["wrist_right"], ROLE_INTRINSICS["wrist_left"]),
    ]
    cm.apply_moves(run.calibration, plan, lambda: None, {})
    return run


def _note(constant: str, bridged: str, phrase: str, assigned: str) -> str:
    return constant.format(bridged=repr(bridged), phrase=phrase, assigned=f"camera {assigned!r}")


def test_after_a_swap_each_role_is_judged_for_the_camera_the_roles_give_it_with_that_cameras_own_stream(tmp_path):
    run = _swapped_on_the_page(tmp_path)
    listing = standing(run.calibration, list(SWAPPED.items()), run.state)
    rows = {row["role"]: row for row in listing["cameras"]}
    assert {role: row["camera"] for role, row in rows.items()} == SWAPPED
    for role, camera in SWAPPED.items():
        row = rows[role]
        # The file under the role is that camera's lens and is held against that camera's picture: no file
        # "solved for" another camera, and no size taken from the other camera's stream.
        assert row["installed"] and row["problems"] == [] and row["plan_problem"] is None
        assert row["stream"]["source_size_wh"] == list(SIZES[camera])
        # What this run applies is said of that camera's stream, with the role the run started it as.
        assert row["started_as"] == STARTED_AS[camera] and row["applied"] is not None
    # The wrists were started in each other's roles: the next start changes what each is published as.
    assert [rows[role]["restart_needed"] for role in SWAPPED] == [False, True, True]
    assert listing["restart_needed"] is True
    assert listing["notes"] == [
        _note(rs.ROLE_FOLLOWS_STATION_NOTE, "left_wrist", "left wrist camera", "right_wrist"),
        _note(rs.ROLE_FOLLOWS_STATION_NOTE, "right_wrist", "right wrist camera", "left_wrist"),
    ]
    assert listing["notes"][0] == (
        "The launcher takes camera 'left_wrist' for the left wrist camera and applies that role's correction to "
        "it, and the station's roles give the left wrist camera to camera 'right_wrist'. The rectification tool "
        "shows the station's camera for the role, with what this run applies to that camera. Start the capture "
        "stack again to apply the station's roles."
    )


STARTED_AS = {camera: role for role, camera in STARTED.items()}


async def test_a_save_of_the_plan_is_accepted_in_that_state_and_a_preview_is_planned_for_the_cameras_stream(
    tmp_path,
):
    run = _swapped_on_the_page(tmp_path)
    host = Host(run.calibration)
    host.roles = dict(SWAPPED)
    (tmp_path / "recordings").mkdir()
    tool = RectificationService(host=host, streams=run.state, output_root=tmp_path / "recordings")
    try:
        saved = await tool.save_plan({"cameras": {"wrist_left": WRIST_VIEW, "wrist_right": WRIST_VIEW}})
        assert [row["camera"] for row in saved["cameras"]] == list(SWAPPED.values())
        assert all(row["problems"] == [] and row["plan_problem"] is None for row in saved["cameras"])
        listed = await tool.listing()
        assert [row["restart_needed"] for row in listed["cameras"]] == [False, True, True]
    finally:
        await tool.aclose()


def test_the_next_start_plans_exactly_that_state_each_wrist_with_its_own_lens_under_its_new_role(tmp_path):
    run = _swapped_on_the_page(tmp_path)
    # As the launcher plans a stream: the lens file of the role the saved roles give it, for the size it sends.
    for role, camera in SWAPPED.items():
        lens = load_intrinsics(run.calibration / ROLE_INTRINSICS[role])
        assert lens.record["camera"] == camera
        plan_rectification(lens, SIZES[camera], OutputGeometry.from_record(SAVED[role]))
    # And the launcher's own planning of a start that reads the saved roles refuses nothing.
    streams = [
        launcher.BridgedStream(camera, launcher.stream_track(camera), SIZES[camera], role)
        for role, camera in SWAPPED.items()
    ]
    again = tmp_path / "run-again"
    again.mkdir()
    assert sorted(launcher.plan_rectifications(streams, run.calibration, again)) == sorted(SWAPPED.values())


def _stream(camera: str, role: str | None) -> CameraStream:
    return CameraStream(camera, camera, role, (640, 480), 2, (320, 240), None)


def _run(**started: str | None) -> StreamsState:
    return StreamsState(cameras={camera: _stream(camera, role) for camera, role in started.items()})


def test_a_roles_camera_is_the_one_the_roles_in_effect_give_it_with_its_own_stream_whatever_it_was_started_as():
    run = _run(cam_b="wrist_left", cam_c="wrist_right", cam_n=None)
    b, c, n = (run.camera(name) for name in ("cam_b", "cam_c", "cam_n"))
    # Bridged under another role, under none, and under its own: the assigned camera's stream.
    assert (
        role_camera(run, "wrist_left", "cam_c") == ("cam_c", c) and bridged_stream(run, "wrist_left", "cam_c") is c
    )
    assert role_camera(run, "wrist_left", "cam_n") == ("cam_n", n)
    assert role_camera(run, "wrist_left", "cam_b") == ("cam_b", b)
    # A camera this run does not bridge, or no camera: the stream the launcher took for the role stands in.
    assert role_camera(run, "wrist_left", "oak") == ("cam_b", b)
    assert role_camera(run, "wrist_left", None) == ("cam_b", b)
    # Not when the roles in effect give that stream's camera to another role: it is shown there.
    assert role_camera(run, "wrist_left", "oak", {"cam_b"}) == ("oak", None)
    assert role_camera(run, "wrist_left", None, {"cam_b"}) == (None, None)
    assert role_camera(run, "ego", "oak", {"cam_b"}) == ("oak", None)


def test_the_note_says_which_camera_the_tool_shows_for_a_role_the_run_started_differently(tmp_path):
    run = _run(cam_b="wrist_left", cam_c="wrist_right")

    def notes(**roles):
        return rs.run_notes([(role, roles.get(role)) for role in ROLE_INTRINSICS], run)

    # The station's camera is bridged: it is the one shown.
    assert notes(wrist_left="cam_c", wrist_right="cam_b") == [
        _note(rs.ROLE_FOLLOWS_STATION_NOTE, "cam_b", "left wrist camera", "cam_c"),
        _note(rs.ROLE_FOLLOWS_STATION_NOTE, "cam_c", "right wrist camera", "cam_b"),
    ]
    # The station's camera is not bridged and the launcher's is nobody else's: the launcher's is shown, as before.
    assert notes(wrist_left="oak", wrist_right="cam_c") == [
        _note(rs.ROLE_DISAGREES_NOTE, "cam_b", "left wrist camera", "oak")
    ]
    # The role is given to no camera and the launcher's camera to another role: no camera is shown for it.
    assert notes(wrist_right="cam_b") == [
        rs.ROLE_SHOWS_NONE_NOTE.format(bridged="'cam_b'", phrase="left wrist camera", assigned="no camera"),
        _note(rs.ROLE_FOLLOWS_STATION_NOTE, "cam_c", "right wrist camera", "cam_b"),
    ]
    assert rs.ROLE_SHOWS_NONE_NOTE.format(bridged="'cam_b'", phrase="left wrist camera", assigned="no camera") == (
        "The launcher takes camera 'cam_b' for the left wrist camera and applies that role's correction to it, "
        "and the station's roles give the left wrist camera to no camera. The rectification tool shows no camera "
        "for the role. Start the capture stack again to apply the station's roles."
    )
    listing = standing(tmp_path, [("ego", None), ("wrist_left", None), ("wrist_right", "cam_b")], run)
    assert [(row["camera"], row["started_as"], row["restart_needed"]) for row in listing["cameras"]] == [
        (None, None, False),
        (None, None, False),
        ("cam_b", "wrist_left", True),
    ]


def test_a_camera_started_with_no_role_waits_for_a_restart_once_the_roles_give_it_one(tmp_path):
    run = _run(cam_b=None, head="ego")
    listing = standing(tmp_path, [("ego", None), ("wrist_left", "cam_b"), ("wrist_right", None)], run)
    # The profile's stream the launcher took for the head camera stands in for a role given to no camera, and
    # nothing waits for it; the camera identified since the start gets its role, and its track, at the next one.
    assert [(row["camera"], row["started_as"], row["restart_needed"]) for row in listing["cameras"]] == [
        ("head", "ego", False),
        ("cam_b", None, True),
        (None, None, False),
    ]


async def test_the_calibration_tools_take_each_roles_camera_from_the_roles_in_effect_after_a_swap(tmp_path):
    run = _swapped_on_the_page(tmp_path / "launched")
    world = World(tmp_path, streams=run.state)
    world.roles.update(SWAPPED)
    world.calibration = run.calibration
    world.offered = frozenset(SWAPPED.values())
    try:
        overview = await world.service.overview(None)
        # Each role's camera is the one the roles now give it, with that camera's own facts of this run; a take
        # for the role records and stamps that camera.
        assert [(camera["role"], camera["camera"]) for camera in overview["cameras"]] == list(SWAPPED.items())
        assert [world.service.camera_for(role) for role in SWAPPED] == list(SWAPPED.values())
        assert [camera["rectified"] for camera in overview["cameras"]] == [True, True, True]
        assert [camera["rectification_waits"] for camera in overview["cameras"]] == [False, True, True]
        assert overview["rectification"]["restart_needed"] is True
        assert overview["rectification"]["notes"] == [
            _note(rs.ROLE_FOLLOWS_STATION_NOTE, "left_wrist", "left wrist camera", "right_wrist"),
            _note(rs.ROLE_FOLLOWS_STATION_NOTE, "right_wrist", "right wrist camera", "left_wrist"),
        ]
    finally:
        await world.service.aclose()
